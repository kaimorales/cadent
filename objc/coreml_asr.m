#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <mach/mach_time.h>
#import <math.h>
#import <stdlib.h>
#import <string.h>
#import "macos_bridge.h"

/* =========================================================================
 * Native Apple Neural Engine (ANE) Streaming ASR:
 * NVIDIA Nemotron Speech Streaming 0.6B CoreML INT8 (160ms chunks)
 *
 * Pure Objective-C + CoreML.framework + Accelerate vDSP (zero Swift, zero ONNX).
 * Runs encoder/decoder/joint strictly on CPU+ANE (MLComputeUnitsCPUAndNeuralEngine),
 * leaving 100% of the Apple Metal GPU free for concurrent speculative LLM execution!
 * ========================================================================= */

#define NM_SAMPLE_RATE   16000
#define NM_N_FFT         512
#define NM_LOG2_FFT      9
#define NM_FREQ_BINS     (NM_N_FFT / 2 + 1) /* 257 */
#define NM_WIN_LEN       400
#define NM_HOP_LEN       160
#define NM_N_MELS        128
#define NM_MEL_CHUNK     17
#define NM_MEL_STRIDE    16
#define NM_OUTPUT_FRAMES 2
#define NM_PRE_CACHE     16
#define NM_BLANK_ID      1024
#define NM_VOCAB_SIZE    1024
#define NM_PREEMPH       0.97f
#define NM_LOG_GUARD     5.9604645e-8f

static double an_now_ms(void) {
    static mach_timebase_info_data_t info = {0, 0};
    if (info.denom == 0) mach_timebase_info(&info);
    return (double)mach_absolute_time() * (double)info.numer / (double)info.denom / 1e6;
}

static double hz_to_mel_slaney(double hz) {
    const double f_sp = 200.0 / 3.0;
    const double min_log_hz = 1000.0;
    const double min_log_mel = min_log_hz / f_sp;
    const double log_step = 0.06875177742094912;
    return (hz < min_log_hz) ? (hz / f_sp) : (min_log_mel + log(hz / min_log_hz) / log_step);
}

static double mel_to_hz_slaney(double mel) {
    const double f_sp = 200.0 / 3.0;
    const double min_log_hz = 1000.0;
    const double min_log_mel = min_log_hz / f_sp;
    const double log_step = 0.06875177742094912;
    return (mel < min_log_mel) ? (mel * f_sp) : (min_log_hz * exp((mel - min_log_mel) * log_step));
}

@interface FFCoreMLNemotronObj : NSObject
@property (nonatomic, strong) MLModel *encoder;
@property (nonatomic, strong) MLModel *decoder;
@property (nonatomic, strong) MLModel *joint;
@property (nonatomic, strong) NSArray<NSString *> *vocab;

/* Persistent CoreML cache tensors (double-buffered fp16 for exact cache_drop_size=1!) */
@property (nonatomic, strong) MLMultiArray *preCache;
@property (nonatomic, strong) MLMultiArray *cacheLastChannelA;
@property (nonatomic, strong) MLMultiArray *cacheLastChannelB;
@property (nonatomic, strong) MLMultiArray *cacheLastTimeA;
@property (nonatomic, strong) MLMultiArray *cacheLastTimeB;
@property (nonatomic, assign) BOOL cacheUseB;
@property (nonatomic, strong) MLMultiArray *cacheLastChannelLen;
@property (nonatomic, strong) MLMultiArray *audioSignalBuf;
@property (nonatomic, strong) MLMultiArray *audioLengthBuf;

/* Decoder + joint reusable tensors */
@property (nonatomic, strong) MLMultiArray *decTokenBuf;
@property (nonatomic, strong) MLMultiArray *decH;
@property (nonatomic, strong) MLMultiArray *decC;
@property (nonatomic, strong) MLMultiArray *decOut;
@property (nonatomic, strong) MLMultiArray *jointEncFrame;

/* Accelerate FFT + Slaney Mel filterbank */
@property (nonatomic, assign) FFTSetup fftSetup;
@property (nonatomic, assign) float *hannWin;       /* [NM_WIN_LEN] */
@property (nonatomic, assign) float *melBasis;      /* [NM_N_MELS * NM_FREQ_BINS] row-major */

/* O(1) incremental audio & mel ring */
@property (nonatomic, strong) NSMutableData *pcmTail;   /* float samples waiting for STFT */
@property (nonatomic, assign) float prevSample;
@property (nonatomic, assign) BOOL havePrevSample;
@property (nonatomic, strong) NSMutableData *melQueue;  /* column-major frames: nFrames * NM_N_MELS floats */
@property (nonatomic, assign) NSInteger melFramesQueued;
@property (nonatomic, assign) NSInteger totalSamples;
@property (nonatomic, assign) NSInteger trailingSilentSamples;
@property (nonatomic, assign) NSInteger melStride;      /* 16 or 17 */
@property (nonatomic, strong) NSMutableString *transcript;
@end

@implementation FFCoreMLNemotronObj

- (void)dealloc {
    if (_fftSetup) vDSP_destroy_fftsetup(_fftSetup);
    free(_hannWin);
    free(_melBasis);
}

static MLMultiArray *make_zero_array(NSArray<NSNumber *> *shape, MLMultiArrayDataType dtype) {
    NSError *err = nil;
    MLMultiArray *arr = [[MLMultiArray alloc] initWithShape:shape dataType:dtype error:&err];
    if (!arr) return nil;
    size_t elem = (dtype == MLMultiArrayDataTypeFloat16) ? 2 : 4;
    memset(arr.dataPointer, 0, (size_t)arr.count * elem);
    return arr;
}

- (BOOL)initMelFrontend {
    _fftSetup = vDSP_create_fftsetup(NM_LOG2_FFT, kFFTRadix2);
    if (!_fftSetup) return NO;

    _hannWin = (float *)calloc(NM_WIN_LEN, sizeof(float));
    for (int i = 0; i < NM_WIN_LEN; i++) {
        _hannWin[i] = 0.5f - 0.5f * cosf((2.0f * (float)M_PI * (float)i) / (float)(NM_WIN_LEN - 1));
    }

    _melBasis = (float *)calloc(NM_N_MELS * NM_FREQ_BINS, sizeof(float));
    double mel_min = hz_to_mel_slaney(0.0);
    double mel_max = hz_to_mel_slaney((double)NM_SAMPLE_RATE / 2.0);
    double mel_pts[NM_N_MELS + 2];
    for (int i = 0; i < NM_N_MELS + 2; i++) {
        double m = mel_min + (mel_max - mel_min) * (double)i / (double)(NM_N_MELS + 1);
        mel_pts[i] = mel_to_hz_slaney(m);
    }
    double fft_freqs[NM_FREQ_BINS];
    for (int k = 0; k < NM_FREQ_BINS; k++) {
        fft_freqs[k] = (double)k * (double)NM_SAMPLE_RATE / (double)NM_N_FFT;
    }
    for (int i = 0; i < NM_N_MELS; i++) {
        double d_lo = mel_pts[i + 1] - mel_pts[i];
        double d_hi = mel_pts[i + 2] - mel_pts[i + 1];
        double enorm = 2.0 / (mel_pts[i + 2] - mel_pts[i]);
        for (int k = 0; k < NM_FREQ_BINS; k++) {
            double lo = (fft_freqs[k] - mel_pts[i]) / d_lo;
            double hi = (mel_pts[i + 2] - fft_freqs[k]) / d_hi;
            double v = fmin(lo, hi);
            if (v < 0.0) v = 0.0;
            _melBasis[i * NM_FREQ_BINS + k] = (float)(v * enorm);
        }
    }
    return YES;
}

- (BOOL)loadFromDir:(NSString *)dir {
    if (![self initMelFrontend]) return NO;

    /* Load vocab.json ({"0": "<unk>", "1": "▁t", ...}) */
    NSString *vocabPath = [dir stringByAppendingPathComponent:@"vocab.json"];
    NSData *vdata = [NSData dataWithContentsOfFile:vocabPath];
    if (!vdata) return NO;
    NSError *err = nil;
    NSDictionary *vdict = [NSJSONSerialization JSONObjectWithData:vdata options:0 error:&err];
    if (![vdict isKindOfClass:[NSDictionary class]]) return NO;
    NSMutableArray<NSString *> *vArr = [NSMutableArray arrayWithCapacity:NM_VOCAB_SIZE];
    for (int i = 0; i < NM_VOCAB_SIZE; i++) {
        NSString *piece = vdict[[NSString stringWithFormat:@"%d", i]];
        [vArr addObject:(piece ? piece : @"")];
    }
    _vocab = vArr;

    /* Pin ASR strictly to CPU + Apple Neural Engine (0% Metal GPU contention with LLM!) */
    MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
    cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;

    NSURL *encUrl = [NSURL fileURLWithPath:[dir stringByAppendingPathComponent:@"encoder.mlmodelc"]];
    NSURL *decUrl = [NSURL fileURLWithPath:[dir stringByAppendingPathComponent:@"decoder.mlmodelc"]];
    NSURL *jntUrl = [NSURL fileURLWithPath:[dir stringByAppendingPathComponent:@"joint.mlmodelc"]];

    _encoder = [MLModel modelWithContentsOfURL:encUrl configuration:cfg error:&err];
    if (!_encoder) {
        fprintf(stderr, "[coreml_asr] encoder load failed: %s\n", err.localizedDescription.UTF8String);
        return NO;
    }
    _decoder = [MLModel modelWithContentsOfURL:decUrl configuration:cfg error:&err];
    if (!_decoder) {
        fprintf(stderr, "[coreml_asr] decoder load failed: %s\n", err.localizedDescription.UTF8String);
        return NO;
    }
    _joint = [MLModel modelWithContentsOfURL:jntUrl configuration:cfg error:&err];
    if (!_joint) {
        fprintf(stderr, "[coreml_asr] joint load failed: %s\n", err.localizedDescription.UTF8String);
        return NO;
    }

    _audioSignalBuf = make_zero_array(@[@1, @NM_N_MELS, @NM_MEL_CHUNK], MLMultiArrayDataTypeFloat32);
    _audioLengthBuf = make_zero_array(@[@1], MLMultiArrayDataTypeInt32);
    _decTokenBuf    = make_zero_array(@[@1, @1], MLMultiArrayDataTypeInt32);
    _jointEncFrame  = make_zero_array(@[@1, @1, @1024], MLMultiArrayDataTypeFloat16);

    _pcmTail = [NSMutableData dataWithCapacity:NM_SAMPLE_RATE * sizeof(float)];
    _melQueue = [NSMutableData dataWithCapacity:64 * NM_N_MELS * sizeof(float)];
    _transcript = [NSMutableString stringWithCapacity:512];
    _melStride = NM_MEL_STRIDE;

    [self resetState];
    /* Warm up ANE pipelines with 1 silent chunk so first real press is instant */
    float z[3200];
    memset(z, 0, sizeof(z));
    [self pushPcm:z count:3200];
    [self resetState];
    return YES;
}

- (void)runDecoderStep:(int32_t)token {
    ((int32_t *)_decTokenBuf.dataPointer)[0] = token;
    NSError *err = nil;
    NSDictionary *inDict = @{
        @"token": [MLFeatureValue featureValueWithMultiArray:_decTokenBuf],
        @"h":     [MLFeatureValue featureValueWithMultiArray:_decH],
        @"c":     [MLFeatureValue featureValueWithMultiArray:_decC],
    };
    MLDictionaryFeatureProvider *prov = [[MLDictionaryFeatureProvider alloc] initWithDictionary:inDict error:&err];
    id<MLFeatureProvider> out = [_decoder predictionFromFeatures:prov error:&err];
    if (!out) return;
    _decOut = [out featureValueForName:@"decoder_output"].multiArrayValue;
    _decH   = [out featureValueForName:@"h_out"].multiArrayValue;
    _decC   = [out featureValueForName:@"c_out"].multiArrayValue;
}

- (void)resetState {
    _preCache            = make_zero_array(@[@1, @NM_N_MELS, @NM_PRE_CACHE], MLMultiArrayDataTypeFloat32);
    _cacheLastChannelA   = make_zero_array(@[@24, @1, @70, @1024], MLMultiArrayDataTypeFloat16);
    _cacheLastChannelB   = make_zero_array(@[@24, @1, @70, @1024], MLMultiArrayDataTypeFloat16);
    _cacheLastTimeA      = make_zero_array(@[@24, @1, @1024, @8], MLMultiArrayDataTypeFloat16);
    _cacheLastTimeB      = make_zero_array(@[@24, @1, @1024, @8], MLMultiArrayDataTypeFloat16);
    _cacheUseB           = NO;
    _cacheLastChannelLen = make_zero_array(@[@1], MLMultiArrayDataTypeInt32);

    _decH = make_zero_array(@[@2, @1, @640], MLMultiArrayDataTypeFloat16);
    _decC = make_zero_array(@[@2, @1, @640], MLMultiArrayDataTypeFloat16);
    [self runDecoderStep:NM_BLANK_ID];

    /* Seed center-pad (n_fft/2 = 256 zeros) at start of stream to match torch.stft(center=True) */
    _pcmTail.length = 0;
    float pad[NM_N_FFT / 2];
    memset(pad, 0, sizeof(pad));
    [_pcmTail appendBytes:pad length:sizeof(pad)];

    _prevSample = 0.0f;
    _havePrevSample = NO;
    _melQueue.length = 0;
    _melFramesQueued = 0;
    _totalSamples = 0;
    _trailingSilentSamples = 0;
    [_transcript setString:@""];
}

/* Compute O(1) incremental log-mel frames from newly arrived PCM samples using Accelerate vDSP. */
- (void)extractIncrementalMelFrames:(const float *)samples count:(NSInteger)count {
    if (count <= 0) return;

    /* Apply causal preemphasis (exact match to NeMo audio[i] - 0.97*audio[i-1]) */
    float *pre = (float *)malloc((size_t)count * sizeof(float));
    if (!pre) return;
    for (NSInteger i = 0; i < count; i++) {
        float x = samples[i];
        pre[i] = _havePrevSample ? (x - NM_PREEMPH * _prevSample) : x;
        _prevSample = x;
        _havePrevSample = YES;
    }
    [_pcmTail appendBytes:pre length:(size_t)count * sizeof(float)];
    free(pre);

    const NSInteger winOffset = (NM_N_FFT - NM_WIN_LEN) / 2; /* 56 */
    NSInteger avail = (NSInteger)(_pcmTail.length / sizeof(float));
    if (avail < NM_N_FFT) return;

    NSInteger nFrames = (avail - NM_N_FFT) / NM_HOP_LEN + 1;
    if (nFrames <= 0) return;

    const float *buf = (const float *)_pcmTail.bytes;
    float fftIn[NM_N_FFT];
    float splitReal[NM_N_FFT / 2];
    float splitImag[NM_N_FFT / 2];
    DSPSplitComplex split = { splitReal, splitImag };
    float powerSpec[NM_FREQ_BINS];
    float melFrame[NM_N_MELS];

    for (NSInteger f = 0; f < nFrames; f++) {
        const float *framePtr = buf + f * NM_HOP_LEN;
        memset(fftIn, 0, sizeof(fftIn));
        vDSP_vmul(framePtr + winOffset, 1, _hannWin, 1, fftIn + winOffset, 1, NM_WIN_LEN);

        /* Pack real samples into even/odd split complex & run in-place 512-pt real FFT */
        vDSP_ctoz((const DSPComplex *)fftIn, 2, &split, 1, NM_N_FFT / 2);
        vDSP_fft_zrip(_fftSetup, &split, 1, NM_LOG2_FFT, FFT_FORWARD);

        /* vDSP_fft_zrip scales output by 2.0 -> divide squared magnitude by 4.0 to match torch.stft! */
        powerSpec[0] = (splitReal[0] * splitReal[0]) * 0.25f;
        powerSpec[NM_N_FFT / 2] = (splitImag[0] * splitImag[0]) * 0.25f;
        for (int k = 1; k < NM_N_FFT / 2; k++) {
            float re = splitReal[k];
            float im = splitImag[k];
            powerSpec[k] = (re * re + im * im) * 0.25f;
        }

        /* mel[128] = melBasis[128 x 257] * powerSpec[257] */
        cblas_sgemv(CblasRowMajor, CblasNoTrans, NM_N_MELS, NM_FREQ_BINS,
                    1.0f, _melBasis, NM_FREQ_BINS, powerSpec, 1, 0.0f, melFrame, 1);

        for (int m = 0; m < NM_N_MELS; m++) {
            float v = melFrame[m];
            if (v < 0.0f) v = 0.0f;
            melFrame[m] = logf(v + NM_LOG_GUARD);
        }
        [_melQueue appendBytes:melFrame length:sizeof(melFrame)];
        _melFramesQueued++;
    }

    /* Drop consumed samples while retaining overlap needed for the next hop */
    NSInteger consumedBytes = nFrames * NM_HOP_LEN * (NSInteger)sizeof(float);
    [_pcmTail replaceBytesInRange:NSMakeRange(0, (NSUInteger)consumedBytes) withBytes:NULL length:0];
}

/* Exact NeMo cache_drop_size=1 reconstruction at the CoreML tensor boundary:
 * encoder.mlmodelc appends all 3 frames (2 chunk + 1 right-context lookahead) into
 * new_cache_last_channel/time; keeping only the 2 committed frames (old[2:] ++ cur[0:2])
 * eliminates the 1.5x temporal KV-cache warp and cuts WER by >3x (~12.3% -> ~4.0%)! */
static void apply_cache_drop1_fp16(MLMultiArray *prevClc, MLMultiArray *newClc, MLMultiArray *outClc,
                                   MLMultiArray *prevClt, MLMultiArray *newClt, MLMultiArray *outClt,
                                   MLMultiArray *cll, int32_t prevLen) {
    NSInteger oL = outClc.strides[0].integerValue, oT = outClc.strides[2].integerValue, oD = outClc.strides[3].integerValue;
    NSInteger pL = prevClc.strides[0].integerValue, pT = prevClc.strides[2].integerValue, pD = prevClc.strides[3].integerValue;
    NSInteger nL = newClc.strides[0].integerValue, nT = newClc.strides[2].integerValue, nD = newClc.strides[3].integerValue;
    __fp16 *oP = (__fp16 *)outClc.dataPointer;
    const __fp16 *pP = (const __fp16 *)prevClc.dataPointer;
    const __fp16 *nP = (const __fp16 *)newClc.dataPointer;
    BOOL fastClc = (oD == 1 && pD == 1 && nD == 1);
    for (int l = 0; l < 24; l++) {
        for (int t = 0; t < 68; t++) {
            __fp16 *dst = oP + l * oL + t * oT;
            const __fp16 *src = pP + l * pL + (t + 2) * pT;
            if (fastClc) memcpy(dst, src, 1024 * sizeof(__fp16));
            else for (int d = 0; d < 1024; d++) dst[d * oD] = src[d * pD];
        }
        for (int k = 0; k < 2; k++) {
            __fp16 *dst = oP + l * oL + (68 + k) * oT;
            const __fp16 *src = nP + l * nL + (67 + k) * nT;
            if (fastClc) memcpy(dst, src, 1024 * sizeof(__fp16));
            else for (int d = 0; d < 1024; d++) dst[d * oD] = src[d * nD];
        }
    }

    NSInteger otL = outClt.strides[0].integerValue, otD = outClt.strides[2].integerValue, otT = outClt.strides[3].integerValue;
    NSInteger ptL = prevClt.strides[0].integerValue, ptD = prevClt.strides[2].integerValue, ptT = prevClt.strides[3].integerValue;
    NSInteger ntL = newClt.strides[0].integerValue, ntD = newClt.strides[2].integerValue, ntT = newClt.strides[3].integerValue;
    __fp16 *otP = (__fp16 *)outClt.dataPointer;
    const __fp16 *ptP = (const __fp16 *)prevClt.dataPointer;
    const __fp16 *ntP = (const __fp16 *)newClt.dataPointer;
    for (int l = 0; l < 24; l++) {
        for (int d = 0; d < 1024; d++) {
            __fp16 *dst = otP + l * otL + d * otD;
            const __fp16 *ps = ptP + l * ptL + d * ptD;
            const __fp16 *ns = ntP + l * ntL + d * ntD;
            for (int t = 0; t < 6; t++) dst[t * otT] = ps[(t + 2) * ptT];
            dst[6 * otT] = ns[5 * ntT];
            dst[7 * otT] = ns[6 * ntT];
        }
    }

    int32_t nextLen = prevLen + 2;
    if (nextLen > 70) nextLen = 70;
    ((int32_t *)cll.dataPointer)[0] = nextLen;
}

/* Execute ONE 160ms Apple Neural Engine encoder pass + greedy RNN-T decoding! */
- (void)runOneChunk:(NSInteger)validFrames decodeAllFrames:(BOOL)decodeAll {
    const float *q = (const float *)_melQueue.bytes;
    float *sig = (float *)_audioSignalBuf.dataPointer;
    NSInteger sM = _audioSignalBuf.strides[1].integerValue;
    NSInteger sT = _audioSignalBuf.strides[2].integerValue;
    /* audio_signal shape is [1, 128, 17] */
    for (int m = 0; m < NM_N_MELS; m++) {
        for (int t = 0; t < NM_MEL_CHUNK; t++) {
            sig[m * sM + t * sT] = (t < validFrames) ? q[t * NM_N_MELS + m] : 0.0f;
        }
    }
    ((int32_t *)_audioLengthBuf.dataPointer)[0] = NM_MEL_CHUNK;

    MLMultiArray *curClc = _cacheUseB ? _cacheLastChannelB : _cacheLastChannelA;
    MLMultiArray *dstClc = _cacheUseB ? _cacheLastChannelA : _cacheLastChannelB;
    MLMultiArray *curClt = _cacheUseB ? _cacheLastTimeB : _cacheLastTimeA;
    MLMultiArray *dstClt = _cacheUseB ? _cacheLastTimeA : _cacheLastTimeB;
    int32_t prevLen = ((int32_t *)_cacheLastChannelLen.dataPointer)[0];

    NSError *err = nil;
    NSDictionary *inDict = @{
        @"audio_signal":           [MLFeatureValue featureValueWithMultiArray:_audioSignalBuf],
        @"audio_length":           [MLFeatureValue featureValueWithMultiArray:_audioLengthBuf],
        @"pre_cache":              [MLFeatureValue featureValueWithMultiArray:_preCache],
        @"cache_last_channel":     [MLFeatureValue featureValueWithMultiArray:curClc],
        @"cache_last_time":        [MLFeatureValue featureValueWithMultiArray:curClt],
        @"cache_last_channel_len": [MLFeatureValue featureValueWithMultiArray:_cacheLastChannelLen],
    };
    MLDictionaryFeatureProvider *prov = [[MLDictionaryFeatureProvider alloc] initWithDictionary:inDict error:&err];
    id<MLFeatureProvider> out = [_encoder predictionFromFeatures:prov error:&err];
    if (!out) {
        fprintf(stderr, "[coreml_asr] encoder predict err: %s\n", err.localizedDescription.UTF8String);
        return;
    }

    _preCache = [out featureValueForName:@"new_pre_cache"].multiArrayValue;
    MLMultiArray *newClc = [out featureValueForName:@"new_cache_last_channel"].multiArrayValue;
    MLMultiArray *newClt = [out featureValueForName:@"new_cache_last_time"].multiArrayValue;
    if (!decodeAll) {
        const char *noDrop = getenv("CADENT_ANE_NO_CACHE_DROP");
        if (noDrop && noDrop[0] == '1') {
            /* Unpatched ablation mode: feed raw exported 3-frame caches back directly */
            if (_cacheUseB) { _cacheLastChannelA = newClc; _cacheLastTimeA = newClt; }
            else            { _cacheLastChannelB = newClc; _cacheLastTimeB = newClt; }
            _cacheLastChannelLen = [out featureValueForName:@"new_cache_last_channel_len"].multiArrayValue;
        } else {
            apply_cache_drop1_fp16(curClc, newClc, dstClc, curClt, newClt, dstClt,
                                   _cacheLastChannelLen, prevLen);
        }
        _cacheUseB = !_cacheUseB;
    }

    MLMultiArray *encOut = [out featureValueForName:@"encoded_output"].multiArrayValue;
    MLMultiArray *encLenArr = [out featureValueForName:@"encoded_length"].multiArrayValue;
    int32_t encLen = ((int32_t *)encLenArr.dataPointer)[0];
    /* During streaming, decode ONLY the 2 committed outputFrames (frame 2 is lookahead).
     * On the very final flush chunk at key-up, decode all 3 frames! */
    int32_t maxFrames = decodeAll ? 3 : NM_OUTPUT_FRAMES;
    if (encLen > maxFrames) encLen = maxFrames;
    if (encLen <= 0) return;

    /* Decode each emitted encoder frame (typically 2 frames per 160ms chunk).
     * encoded_output is fp16 [1, 3, 1024] — respect CoreML ANE strides! */
    NSInteger encST = encOut.strides[1].integerValue;
    NSInteger encSD = encOut.strides[2].integerValue;
    NSInteger jSD   = _jointEncFrame.strides[2].integerValue;
    const __fp16 *encPtr16 = (const __fp16 *)encOut.dataPointer;
    const float  *encPtr32 = (const float *)encOut.dataPointer;
    BOOL encIs16 = (encOut.dataType == MLMultiArrayDataTypeFloat16);
    __fp16 *jEncPtr = (__fp16 *)_jointEncFrame.dataPointer;

    for (int32_t t = 0; t < encLen; t++) {
        if (encIs16) {
            if (encSD == 1 && jSD == 1) {
                memcpy(jEncPtr, encPtr16 + t * encST, 1024 * sizeof(__fp16));
            } else {
                for (int d = 0; d < 1024; d++) jEncPtr[d * jSD] = encPtr16[t * encST + d * encSD];
            }
        } else {
            for (int d = 0; d < 1024; d++) jEncPtr[d * jSD] = (__fp16)encPtr32[t * encST + d * encSD];
        }
        for (int sym = 0; sym < 10; sym++) {
            NSDictionary *jIn = @{
                @"decoder_output": [MLFeatureValue featureValueWithMultiArray:_decOut],
                @"encoder_output": [MLFeatureValue featureValueWithMultiArray:_jointEncFrame],
            };
            MLDictionaryFeatureProvider *jProv = [[MLDictionaryFeatureProvider alloc] initWithDictionary:jIn error:&err];
            id<MLFeatureProvider> jOut = [_joint predictionFromFeatures:jProv error:&err];
            if (!jOut) break;
            MLMultiArray *logitsArr = [jOut featureValueForName:@"logits"].multiArrayValue;
            NSInteger lSV = logitsArr.strides[2].integerValue;
            BOOL logIs16 = (logitsArr.dataType == MLMultiArrayDataTypeFloat16);
            const __fp16 *logits16 = (const __fp16 *)logitsArr.dataPointer;
            const float  *logits32 = (const float *)logitsArr.dataPointer;

            int bestId = 0;
            float bestVal = logIs16 ? (float)logits16[0] : logits32[0];
            for (int v = 1; v <= NM_BLANK_ID; v++) {
                float lv = logIs16 ? (float)logits16[v * lSV] : logits32[v * lSV];
                if (lv > bestVal) {
                    bestVal = lv;
                    bestId = v;
                }
            }
            if (bestId == NM_BLANK_ID) break;
            if (bestId >= 0 && bestId < NM_VOCAB_SIZE) {
                NSString *piece = _vocab[(NSUInteger)bestId];
                if (![piece isEqualToString:@"<unk>"]) {
                    [_transcript appendString:piece];
                }
            }
            [self runDecoderStep:(int32_t)bestId];
        }
    }
}

- (void)pushPcm:(const float *)samples count:(NSInteger)count {
    if (!samples || count <= 0) return;
    _totalSamples += count;

    /* Track trailing silence so finish() knows if right-context was already flushed! */
    float sumSq = 0.0f;
    for (NSInteger i = 0; i < count; i++) sumSq += samples[i] * samples[i];
    float rms = sqrtf(sumSq / (float)count);
    if (rms < 0.008f) {
        _trailingSilentSamples += count;
    } else {
        _trailingSilentSamples = 0;
    }

    [self extractIncrementalMelFrames:samples count:count];
    while (_melFramesQueued >= NM_MEL_CHUNK) {
        [self runOneChunk:NM_MEL_CHUNK decodeAllFrames:NO];
        NSInteger dropFrames = _melStride;
        NSInteger dropBytes = dropFrames * NM_N_MELS * (NSInteger)sizeof(float);
        [_melQueue replaceBytesInRange:NSMakeRange(0, (NSUInteger)dropBytes) withBytes:NULL length:0];
        _melFramesQueued -= dropFrames;
    }
}

- (NSString *)formattedTranscript {
    NSString *s = [_transcript stringByReplacingOccurrencesOfString:@"\u2581" withString:@" "];
    return [s stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
}

- (NSString *)finishAndMeasure:(double *)finalizeMsOut {
    double t0 = an_now_ms();
    if (_totalSamples < 1600) {
        if (finalizeMsOut) *finalizeMsOut = an_now_ms() - t0;
        [self resetState];
        return @"";
    }

    /* If >= 160ms of pure silence has ALREADY been encoded after the last speech frame
     * (all remaining queued frames are also pure silence), every word + right-context
     * is ALREADY decoded! -> ~0.01 ms at key-up!! */
    NSInteger unencodedSamples = _melFramesQueued * NM_HOP_LEN + NM_N_FFT / 2;
    NSInteger encodedSilentSamples = _trailingSilentSamples - unencodedSamples;
    BOOL alreadyFlushed = (encodedSilentSamples >= 2560);
    if (!alreadyFlushed) {
        /* 1-chunk smart flush: decodeAllFrames=YES emits all 3 frames (240ms!), recovering
         * every word in ONE ~11ms ANE pass unless active speech sits on the very last frame (>=16). */
        BOOL needExtraChunk = (_melFramesQueued >= 16 && _trailingSilentSamples < 800);
        NSInteger needFrames = NM_MEL_CHUNK - _melFramesQueued;
        if (needFrames < 1) needFrames = 1;
        NSInteger padSamples = needFrames * NM_HOP_LEN + NM_N_FFT / 2;
        float *zeros = (float *)calloc((size_t)padSamples, sizeof(float));
        if (zeros) {
            [self extractIncrementalMelFrames:zeros count:padSamples];
            free(zeros);
        }
        while (_melFramesQueued >= NM_MEL_CHUNK) {
            BOOL isLast = !needExtraChunk && (_melFramesQueued - _melStride < NM_MEL_CHUNK);
            [self runOneChunk:NM_MEL_CHUNK decodeAllFrames:isLast];
            NSInteger dropBytes = _melStride * NM_N_MELS * (NSInteger)sizeof(float);
            [_melQueue replaceBytesInRange:NSMakeRange(0, (NSUInteger)dropBytes) withBytes:NULL length:0];
            _melFramesQueued -= _melStride;
        }
        if (needExtraChunk) {
            float tailSil[NM_MEL_STRIDE * NM_HOP_LEN];
            memset(tailSil, 0, sizeof(tailSil));
            [self extractIncrementalMelFrames:tailSil count:NM_MEL_STRIDE * NM_HOP_LEN];
            if (_melFramesQueued >= NM_MEL_CHUNK) {
                [self runOneChunk:NM_MEL_CHUNK decodeAllFrames:YES];
            }
        }
    }

    NSString *result = [self formattedTranscript];
    if (finalizeMsOut) *finalizeMsOut = an_now_ms() - t0;
    [self resetState];
    return result;
}

@end

/* =========================================================================
 * C FFI exports
 * ========================================================================= */

struct FFCoreMLNemotron {
    void *obj_retained;
};

FFCoreMLNemotron *ff_coreml_nemotron_create(const char *model_dir) {
    if (!model_dir || !model_dir[0]) return NULL;
    @autoreleasepool {
        NSString *dir = [NSString stringWithUTF8String:model_dir];
        FFCoreMLNemotronObj *obj = [[FFCoreMLNemotronObj alloc] init];
        if (![obj loadFromDir:dir]) return NULL;
        FFCoreMLNemotron *eng = (FFCoreMLNemotron *)calloc(1, sizeof(FFCoreMLNemotron));
        if (!eng) return NULL;
        eng->obj_retained = (void *)CFBridgingRetain(obj);
        return eng;
    }
}

void ff_coreml_nemotron_destroy(FFCoreMLNemotron *eng) {
    if (!eng) return;
    @autoreleasepool {
        if (eng->obj_retained) {
            (void)(__bridge_transfer id)eng->obj_retained;
            eng->obj_retained = NULL;
        }
        free(eng);
    }
}

void ff_coreml_nemotron_reset(FFCoreMLNemotron *eng) {
    if (!eng || !eng->obj_retained) return;
    @autoreleasepool {
        FFCoreMLNemotronObj *obj = (__bridge FFCoreMLNemotronObj *)eng->obj_retained;
        [obj resetState];
    }
}

void ff_coreml_nemotron_push_pcm(FFCoreMLNemotron *eng, const float *samples, int32_t count) {
    if (!eng || !eng->obj_retained || !samples || count <= 0) return;
    @autoreleasepool {
        FFCoreMLNemotronObj *obj = (__bridge FFCoreMLNemotronObj *)eng->obj_retained;
        [obj pushPcm:samples count:(NSInteger)count];
    }
}

char *ff_coreml_nemotron_get_partial(FFCoreMLNemotron *eng) {
    if (!eng || !eng->obj_retained) return NULL;
    @autoreleasepool {
        FFCoreMLNemotronObj *obj = (__bridge FFCoreMLNemotronObj *)eng->obj_retained;
        NSString *s = [obj formattedTranscript];
        return s.length > 0 ? strdup(s.UTF8String) : NULL;
    }
}

char *ff_coreml_nemotron_finish(FFCoreMLNemotron *eng, double *finalize_ms_out) {
    if (!eng || !eng->obj_retained) return NULL;
    @autoreleasepool {
        FFCoreMLNemotronObj *obj = (__bridge FFCoreMLNemotronObj *)eng->obj_retained;
        NSString *s = [obj finishAndMeasure:finalize_ms_out];
        return strdup(s.UTF8String);
    }
}
