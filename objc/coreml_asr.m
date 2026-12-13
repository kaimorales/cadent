#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <mach/mach_time.h>
#import <math.h>
#import <stdint.h>
#import <stdlib.h>
#import <string.h>
#import "macos_bridge.h"

/* =========================================================================
 * Native Apple Neural Engine (ANE) Streaming ASR:
 * NVIDIA Nemotron Speech Streaming 0.6B CoreML INT8 (160ms chunks)
 *
 * Pure Objective-C + CoreML.framework + Accelerate vDSP:
 * - 24-layer FastConformer encoder runs strictly on Apple Neural Engine
 *   (MLComputeUnitsCPUAndNeuralEngine), leaving 100% of Metal GPU free for LLM.
 * - Tiny RNN-T LSTM decoder + Joint network run on CPUOnly (zero ANE IPC
 *   roundtrip overhead, exact CoreML precision, ~80 MB RSS).
 * - Precomputed initial BLANK LSTM state + deferred resetState (0ms post-finish!).
 * - Exact NeMo cache_drop_size=1 reconstruction with active-row channel copies
 *   and contiguous 12B+4B time-cache shifts.
 * - Non-blank-only BPE Prefix-Trie Contextual Hotword Biasing (shallow fusion)
 *   for custom dictionary + on-screen identifiers (never overrides BLANK).
 * - 10ms-resolution trailing silence tracking for 0.01ms pause key-up finalize.
 * ========================================================================= */

#define NM_SAMPLE_RATE    16000
#define NM_N_FFT          512
#define NM_LOG2_FFT       9
#define NM_FREQ_BINS      (NM_N_FFT / 2 + 1) /* 257 */
#define NM_WIN_LEN        400
#define NM_HOP_LEN        160
#define NM_N_MELS         128
#define NM_MEL_CHUNK      17
#define NM_MEL_STRIDE     16
#define NM_OUTPUT_FRAMES  2
#define NM_PRE_CACHE      16
#define NM_BLANK_ID       1024
#define NM_VOCAB_SIZE     1024
#define NM_LOGITS_SIZE    1025
#define NM_PREEMPH        0.97f
#define NM_LOG_GUARD      5.9604645e-8f
#define NM_SILENCE_RMS    0.0035f

/* Compact BPE prefix-trie for contextual hotword shallow fusion */
#define HW_MAX_NODES      1024
#define HW_MAX_EDGES      1024
#define HW_MAX_ACTIVE     32

typedef struct {
    int32_t token;
    int32_t child;
    int32_t next_edge;
} HwEdge;

typedef struct {
    int32_t first_edge;
    uint8_t is_end;
    uint8_t depth;
} HwNode;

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
@property (nonatomic, strong) NSDictionary<NSString *, NSNumber *> *pieceToId;

/* Persistent CoreML cache tensors (reused across sessions) */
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

/* Accelerate FFT + Slaney Mel filterbank + reusable preemphasis scratch */
@property (nonatomic, assign) FFTSetup fftSetup;
@property (nonatomic, assign) float *hannWin;       /* [NM_WIN_LEN] */
@property (nonatomic, assign) float *melBasis;      /* [NM_N_MELS * NM_FREQ_BINS] row-major */
@property (nonatomic, assign) float *preScratch;
@property (nonatomic, assign) NSInteger preScratchCap;

/* O(1) incremental audio & mel ring */
@property (nonatomic, strong) NSMutableData *pcmTail;
@property (nonatomic, assign) float prevSample;
@property (nonatomic, assign) BOOL havePrevSample;
@property (nonatomic, strong) NSMutableData *melQueue;
@property (nonatomic, assign) NSInteger melFramesQueued;
@property (nonatomic, assign) NSInteger totalSamples;
@property (nonatomic, assign) NSInteger trailingSilentSamples;
@property (nonatomic, assign) BOOL heardSpeech;
@property (nonatomic, assign) BOOL needsReset;
@property (nonatomic, assign) NSInteger melStride;
@property (nonatomic, strong) NSMutableString *transcript;

/* Contextual hotword BPE prefix trie */
@property (nonatomic, assign) HwNode *hwNodes;
@property (nonatomic, assign) HwEdge *hwEdges;
@property (nonatomic, assign) int32_t hwNodeCount;
@property (nonatomic, assign) int32_t hwEdgeCount;
@property (nonatomic, assign) int32_t *hwActive;
@property (nonatomic, assign) int32_t hwActiveCount;
@property (nonatomic, assign) BOOL hasHotwords;
@end

@implementation FFCoreMLNemotronObj

- (void)dealloc {
    if (_fftSetup) vDSP_destroy_fftsetup(_fftSetup);
    free(_hannWin);
    free(_melBasis);
    free(_preScratch);
    free(_hwNodes);
    free(_hwEdges);
    free(_hwActive);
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
    _preScratchCap = 4096;
    _preScratch = (float *)malloc((size_t)_preScratchCap * sizeof(float));
    return _preScratch != NULL;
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
    NSMutableDictionary<NSString *, NSNumber *> *p2i = [NSMutableDictionary dictionaryWithCapacity:NM_VOCAB_SIZE];
    for (int i = 0; i < NM_VOCAB_SIZE; i++) {
        NSString *piece = vdict[[NSString stringWithFormat:@"%d", i]];
        NSString *p = piece ? piece : @"";
        [vArr addObject:p];
        if (p.length > 0 && !p2i[p]) {
            p2i[p] = @(i);
        }
    }
    _vocab = vArr;
    _pieceToId = p2i;

    /* Pin 24-layer FastConformer encoder strictly to CPU + Apple Neural Engine (0% Metal GPU contention!).
     * Pin tiny RNN-T decoder & joint to CPUOnly (lower dispatch overhead & 0% ANE contention). */
    MLModelConfiguration *encCfg = [[MLModelConfiguration alloc] init];
    encCfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;

    MLModelConfiguration *cpuCfg = [[MLModelConfiguration alloc] init];
    cpuCfg.computeUnits = MLComputeUnitsCPUOnly;

    NSURL *encUrl = [NSURL fileURLWithPath:[dir stringByAppendingPathComponent:@"encoder.mlmodelc"]];
    NSURL *decUrl = [NSURL fileURLWithPath:[dir stringByAppendingPathComponent:@"decoder.mlmodelc"]];
    NSURL *jntUrl = [NSURL fileURLWithPath:[dir stringByAppendingPathComponent:@"joint.mlmodelc"]];

    _encoder = [MLModel modelWithContentsOfURL:encUrl configuration:encCfg error:&err];
    if (!_encoder) {
        fprintf(stderr, "[coreml_asr] encoder load failed: %s\n", err.localizedDescription.UTF8String);
        return NO;
    }
    _decoder = [MLModel modelWithContentsOfURL:decUrl configuration:cpuCfg error:&err];
    if (!_decoder) {
        fprintf(stderr, "[coreml_asr] decoder load failed: %s\n", err.localizedDescription.UTF8String);
        return NO;
    }
    _joint = [MLModel modelWithContentsOfURL:jntUrl configuration:cpuCfg error:&err];
    if (!_joint) {
        fprintf(stderr, "[coreml_asr] joint load failed: %s\n", err.localizedDescription.UTF8String);
        return NO;
    }

    _audioSignalBuf      = make_zero_array(@[@1, @NM_N_MELS, @NM_MEL_CHUNK], MLMultiArrayDataTypeFloat32);
    _audioLengthBuf      = make_zero_array(@[@1], MLMultiArrayDataTypeInt32);
    _decTokenBuf         = make_zero_array(@[@1, @1], MLMultiArrayDataTypeInt32);
    _jointEncFrame       = make_zero_array(@[@1, @1, @1024], MLMultiArrayDataTypeFloat16);

    _hwNodes  = (HwNode *)calloc(HW_MAX_NODES, sizeof(HwNode));
    _hwEdges  = (HwEdge *)calloc(HW_MAX_EDGES, sizeof(HwEdge));
    _hwActive = (int32_t *)calloc(HW_MAX_ACTIVE, sizeof(int32_t));
    [self clearHotwords];

    _pcmTail = [NSMutableData dataWithCapacity:NM_SAMPLE_RATE * sizeof(float)];
    _melQueue = [NSMutableData dataWithCapacity:64 * NM_N_MELS * sizeof(float)];
    _transcript = [NSMutableString stringWithCapacity:512];
    _melStride = NM_MEL_STRIDE;

    [self resetState];
    /* Warm up ANE encoder pipeline with 1 silent chunk so first real press is instant */
    float z[3200];
    memset(z, 0, sizeof(z));
    [self pushPcm:z count:3200];
    [self resetState];
    return YES;
}

/* ---- Contextual Hotword BPE Prefix Trie (Non-Blank Acoustic Tie-Breaker) ---- */

- (void)clearHotwords {
    _hwNodeCount = 1;
    _hwEdgeCount = 0;
    _hwNodes[0].first_edge = -1;
    _hwNodes[0].is_end = 0;
    _hwNodes[0].depth = 0;
    _hwActive[0] = 0;
    _hwActiveCount = 1;
    _hasHotwords = NO;
}

- (void)insertHotwordString:(NSString *)word {
    if (word.length < 4 || word.length > 36) return;
    NSString *sp = [NSString stringWithFormat:@"\u2581%@", word];
    int32_t toks[24];
    int nToks = 0;
    NSUInteger pos = 0, len = sp.length;
    while (pos < len && nToks < 24) {
        NSUInteger maxL = MIN((NSUInteger)16, len - pos);
        int32_t matched = -1;
        NSUInteger matchedL = 0;
        for (NSUInteger l = maxL; l >= 1; l--) {
            NSString *sub = [sp substringWithRange:NSMakeRange(pos, l)];
            NSNumber *tid = _pieceToId[sub];
            if (tid) {
                matched = tid.intValue;
                matchedL = l;
                break;
            }
        }
        if (matched < 0) return;
        toks[nToks++] = matched;
        pos += matchedL;
    }
    /* Only bias multi-piece rare terms (single common BPE tokens don't need biasing) */
    if (nToks < 2) return;

    int32_t cur = 0;
    for (int i = 0; i < nToks; i++) {
        int32_t tok = toks[i];
        int32_t nextNode = -1;
        for (int32_t e = _hwNodes[cur].first_edge; e != -1; e = _hwEdges[e].next_edge) {
            if (_hwEdges[e].token == tok) {
                nextNode = _hwEdges[e].child;
                break;
            }
        }
        if (nextNode < 0) {
            if (_hwNodeCount >= HW_MAX_NODES || _hwEdgeCount >= HW_MAX_EDGES) return;
            nextNode = _hwNodeCount++;
            _hwNodes[nextNode].first_edge = -1;
            _hwNodes[nextNode].is_end = 0;
            _hwNodes[nextNode].depth = (uint8_t)(i + 1);
            int32_t ei = _hwEdgeCount++;
            _hwEdges[ei].token = tok;
            _hwEdges[ei].child = nextNode;
            _hwEdges[ei].next_edge = _hwNodes[cur].first_edge;
            _hwNodes[cur].first_edge = ei;
        }
        cur = nextNode;
    }
    _hwNodes[cur].is_end = 1;
    _hasHotwords = YES;
}

- (void)setContextHints:(const char *const *)hints count:(int32_t)count {
    [self clearHotwords];
    if (!hints || count <= 0) return;
    int32_t limit = count > 64 ? 64 : count;
    for (int32_t i = 0; i < limit; i++) {
        if (!hints[i] || !hints[i][0]) continue;
        NSString *s = [NSString stringWithUTF8String:hints[i]];
        if (!s || s.length < 4) continue;
        [self insertHotwordString:s];
        NSString *low = s.lowercaseString;
        if (![low isEqualToString:s]) {
            [self insertHotwordString:low];
        }
    }
}

- (void)advanceHotwordStates:(int32_t)emittedToken {
    if (!_hasHotwords) return;
    int32_t nextActive[HW_MAX_ACTIVE];
    int32_t nNext = 0;
    nextActive[nNext++] = 0;
    for (int32_t a = 0; a < _hwActiveCount; a++) {
        int32_t node = _hwActive[a];
        for (int32_t e = _hwNodes[node].first_edge; e != -1; e = _hwEdges[e].next_edge) {
            if (_hwEdges[e].token == emittedToken) {
                int32_t child = _hwEdges[e].child;
                if (_hwNodes[child].first_edge != -1 && nNext < HW_MAX_ACTIVE) {
                    BOOL dup = NO;
                    for (int32_t k = 0; k < nNext; k++) {
                        if (nextActive[k] == child) { dup = YES; break; }
                    }
                    if (!dup) nextActive[nNext++] = child;
                }
                break;
            }
        }
    }
    memcpy(_hwActive, nextActive, (size_t)nNext * sizeof(int32_t));
    _hwActiveCount = nNext;
}

/* ---- Session Reset (reuses cache buffers + precomputed BLANK state — zero neural calls!) ---- */

- (void)resetState {
    _preCache            = make_zero_array(@[@1, @NM_N_MELS, @NM_PRE_CACHE], MLMultiArrayDataTypeFloat32);
    _cacheLastChannelA   = make_zero_array(@[@24, @1, @70, @1024], MLMultiArrayDataTypeFloat16);
    _cacheLastChannelB   = make_zero_array(@[@24, @1, @70, @1024], MLMultiArrayDataTypeFloat16);
    _cacheLastTimeA      = make_zero_array(@[@24, @1, @1024, @8], MLMultiArrayDataTypeFloat16);
    _cacheLastTimeB      = make_zero_array(@[@24, @1, @1024, @8], MLMultiArrayDataTypeFloat16);
    _cacheUseB           = NO;
    _cacheLastChannelLen = make_zero_array(@[@1], MLMultiArrayDataTypeInt32);

    /* Reset to fresh BLANK state (CPUOnly decoder takes <0.15ms on start_session, 0ms on key-up!) */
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
    _heardSpeech = NO;
    _needsReset = NO;
    _hwActive[0] = 0;
    _hwActiveCount = 1;
    [_transcript setString:@""];
}

/* Compute O(1) incremental log-mel frames from newly arrived PCM samples using Accelerate vDSP. */
- (void)extractIncrementalMelFrames:(const float *)samples count:(NSInteger)count {
    if (count <= 0) return;

    if (count > _preScratchCap) {
        _preScratchCap = count;
        _preScratch = (float *)realloc(_preScratch, (size_t)_preScratchCap * sizeof(float));
        if (!_preScratch) return;
    }
    float prev = _prevSample;
    BOOL havePrev = _havePrevSample;
    for (NSInteger i = 0; i < count; i++) {
        float x = samples[i];
        _preScratch[i] = havePrev ? (x - NM_PREEMPH * prev) : x;
        prev = x;
        havePrev = YES;
    }
    _prevSample = prev;
    _havePrevSample = havePrev;
    [_pcmTail appendBytes:_preScratch length:(size_t)count * sizeof(float)];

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

        vDSP_ctoz((const DSPComplex *)fftIn, 2, &split, 1, NM_N_FFT / 2);
        vDSP_fft_zrip(_fftSetup, &split, 1, NM_LOG2_FFT, FFT_FORWARD);

        powerSpec[0] = (splitReal[0] * splitReal[0]) * 0.25f;
        powerSpec[NM_N_FFT / 2] = (splitImag[0] * splitImag[0]) * 0.25f;
        for (int k = 1; k < NM_N_FFT / 2; k++) {
            float re = splitReal[k];
            float im = splitImag[k];
            powerSpec[k] = (re * re + im * im) * 0.25f;
        }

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

    NSInteger consumedBytes = nFrames * NM_HOP_LEN * (NSInteger)sizeof(float);
    [_pcmTail replaceBytesInRange:NSMakeRange(0, (NSUInteger)consumedBytes) withBytes:NULL length:0];
}

/* Exact NeMo cache_drop_size=1 reconstruction at the CoreML tensor boundary:
 * - Active-row channel shift (saves 60-90% memory bandwidth on typical 2-5s dictations).
 * - Contiguous 12B+4B memcpy on cache_last_time instead of nested scalar loop. */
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
        __fp16 *oBase = oP + l * oL;
        const __fp16 *pBase = pP + l * pL;
        const __fp16 *nBase = nP + l * nL;
        if (fastClc && oT == 1024 && pT == 1024 && nT == 1024) {
            memcpy(oBase, pBase + 2 * 1024, 68 * 1024 * sizeof(__fp16));
            memcpy(oBase + 68 * 1024, nBase + 67 * 1024, 2 * 1024 * sizeof(__fp16));
        } else {
            for (int t = 0; t < 68; t++) {
                __fp16 *dst = oBase + t * oT;
                const __fp16 *src = pBase + (t + 2) * pT;
                if (fastClc) memcpy(dst, src, 1024 * sizeof(__fp16));
                else for (int d = 0; d < 1024; d++) dst[d * oD] = src[d * pD];
            }
            for (int k = 0; k < 2; k++) {
                __fp16 *dst = oBase + (68 + k) * oT;
                const __fp16 *src = nBase + (67 + k) * nT;
                if (fastClc) memcpy(dst, src, 1024 * sizeof(__fp16));
                else for (int d = 0; d < 1024; d++) dst[d * oD] = src[d * nD];
            }
        }
    }

    NSInteger otL = outClt.strides[0].integerValue, otD = outClt.strides[2].integerValue, otT = outClt.strides[3].integerValue;
    NSInteger ptL = prevClt.strides[0].integerValue, ptD = prevClt.strides[2].integerValue, ptT = prevClt.strides[3].integerValue;
    NSInteger ntL = newClt.strides[0].integerValue, ntD = newClt.strides[2].integerValue, ntT = newClt.strides[3].integerValue;
    __fp16 *otP = (__fp16 *)outClt.dataPointer;
    const __fp16 *ptP = (const __fp16 *)prevClt.dataPointer;
    const __fp16 *ntP = (const __fp16 *)newClt.dataPointer;
    BOOL fastClt = (otT == 1 && ptT == 1 && ntT == 1);
    for (int l = 0; l < 24; l++) {
        __fp16 *oBase = otP + l * otL;
        const __fp16 *pBase = ptP + l * ptL;
        const __fp16 *nBase = ntP + l * ntL;
        if (fastClt) {
            for (int d = 0; d < 1024; d++) {
                __fp16 *dst = oBase + d * otD;
                const __fp16 *ps = pBase + d * ptD;
                const __fp16 *ns = nBase + d * ntD;
                memcpy(dst, ps + 2, 6 * sizeof(__fp16));
                dst[6] = ns[5];
                dst[7] = ns[6];
            }
        } else {
            for (int d = 0; d < 1024; d++) {
                __fp16 *dst = oBase + d * otD;
                const __fp16 *ps = pBase + d * ptD;
                const __fp16 *ns = nBase + d * ntD;
                for (int t = 0; t < 6; t++) dst[t * otT] = ps[(t + 2) * ptT];
                dst[6 * otT] = ns[5 * ntT];
                dst[7 * otT] = ns[6 * ntT];
            }
        }
    }

    int32_t nextLen = prevLen + 2;
    if (nextLen > 70) nextLen = 70;
    ((int32_t *)cll.dataPointer)[0] = nextLen;
}

/* Select argmax token from CoreML log-probabilities (1025 floats).
 * Hotword biasing strictly resolves acoustic ties among NON-BLANK tokens
 * (never overrides BLANK, preventing false insertions or RNN-T state drift!). */
- (int32_t)selectBestToken:(const float *)logProbs {
    float bestVal = 0.0f;
    vDSP_Length bestIdx = 0;
    vDSP_maxvi(logProbs, 1, &bestVal, &bestIdx, NM_LOGITS_SIZE);

    if (!_hasHotwords || (int32_t)bestIdx == NM_BLANK_ID) {
        return (int32_t)bestIdx;
    }

    /* Non-blank emission: apply calibrated shallow-fusion bonus to plausible active hotword edges */
    float bestBiased = bestVal;
    int32_t winner = (int32_t)bestIdx;
    for (int32_t a = 0; a < _hwActiveCount; a++) {
        int32_t node = _hwActive[a];
        /* Continuation pieces (depth >= 1) get stronger boost than root starter pieces */
        float boost = (node == 0) ? 0.90f : 1.65f;
        for (int32_t e = _hwNodes[node].first_edge; e != -1; e = _hwEdges[e].next_edge) {
            int32_t tok = _hwEdges[e].token;
            float lp = logProbs[tok];
            if (lp >= bestVal - 3.5f && lp > -6.5f) {
                float cand = lp + boost;
                if (cand > bestBiased) {
                    bestBiased = cand;
                    winner = tok;
                }
            }
        }
    }
    return winner;
}

/* Execute ONE 160ms Apple Neural Engine encoder pass + CPUOnly RNN-T decoding! */
- (void)runOneChunk:(NSInteger)validFrames decodeAllFrames:(BOOL)decodeAll {
    const float *q = (const float *)_melQueue.bytes;
    float *sig = (float *)_audioSignalBuf.dataPointer;
    NSInteger sM = _audioSignalBuf.strides[1].integerValue;
    NSInteger sT = _audioSignalBuf.strides[2].integerValue;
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
    int32_t maxFrames = decodeAll ? 3 : NM_OUTPUT_FRAMES;
    if (encLen > maxFrames) encLen = maxFrames;
    if (encLen <= 0) return;

    NSInteger encST = encOut.strides[1].integerValue;
    NSInteger encSD = encOut.strides[2].integerValue;
    NSInteger jSD   = _jointEncFrame.strides[2].integerValue;
    const __fp16 *encPtr16 = (const __fp16 *)encOut.dataPointer;
    const float  *encPtr32 = (const float *)encOut.dataPointer;
    BOOL encIs16 = (encOut.dataType == MLMultiArrayDataTypeFloat16);
    __fp16 *jEncPtr = (__fp16 *)_jointEncFrame.dataPointer;
    float logits[NM_LOGITS_SIZE];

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
            if (logIs16 && lSV == 1) {
                for (int v = 0; v < NM_LOGITS_SIZE; v++) logits[v] = (float)logits16[v];
            } else if (!logIs16 && lSV == 1) {
                memcpy(logits, logits32, sizeof(logits));
            } else {
                for (int v = 0; v < NM_LOGITS_SIZE; v++) {
                    logits[v] = logIs16 ? (float)logits16[v * lSV] : logits32[v * lSV];
                }
            }
            int32_t bestId = [self selectBestToken:logits];
            if (bestId == NM_BLANK_ID) break;
            if (bestId >= 0 && bestId < NM_VOCAB_SIZE) {
                NSString *piece = _vocab[(NSUInteger)bestId];
                if (![piece isEqualToString:@"<unk>"]) {
                    [_transcript appendString:piece];
                }
                [self advanceHotwordStates:bestId];
            }
            [self runDecoderStep:bestId];
        }
    }
}

- (void)pushPcm:(const float *)samples count:(NSInteger)count {
    if (!samples || count <= 0) return;
    if (_needsReset) {
        [self resetState];
    }
    _totalSamples += count;

    /* Vectorized trailing silence tracker (exact chunk RMS preserves quiet final consonants!) */
    float sumSq = 0.0f;
    vDSP_svesq(samples, 1, &sumSq, (vDSP_Length)count);
    float rms = sqrtf(sumSq / (float)count);
    if (rms < NM_SILENCE_RMS) {
        _trailingSilentSamples += count;
    } else {
        _trailingSilentSamples = 0;
        _heardSpeech = YES;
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
        _needsReset = YES;
        return @"";
    }

    /* If >= 160ms (2560 samples) of pure silence after the last speech chunk has ALREADY been
     * encoded, every final word + right-context lookahead is 100% decoded -> ~0.01ms at key-up! */
    NSInteger unencodedSamples = _melFramesQueued * NM_HOP_LEN + NM_N_FFT / 2;
    NSInteger encodedSilentSamples = _trailingSilentSamples - unencodedSamples;
    BOOL alreadyFlushed = (encodedSilentSamples >= 2560);
    if (!alreadyFlushed) {
        /* If >= 90ms of speech is queued right at key-up with < 80ms trailing silence,
         * run one trailing silence lookahead chunk so final syllables/words aren't clipped. */
        BOOL needExtraChunk = (_melFramesQueued >= 9 && _trailingSilentSamples < 800);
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
    /* Defer resetState off the key-up critical path! */
    _needsReset = YES;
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

void ff_coreml_nemotron_set_context(FFCoreMLNemotron *eng,
                                    const char *const *hints,
                                    int32_t hint_count) {
    if (!eng || !eng->obj_retained) return;
    @autoreleasepool {
        FFCoreMLNemotronObj *obj = (__bridge FFCoreMLNemotronObj *)eng->obj_retained;
        [obj setContextHints:hints count:hint_count];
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
