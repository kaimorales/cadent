#import <AVFoundation/AVFoundation.h>
#import <Foundation/Foundation.h>
#import <Speech/Speech.h>
#import <dispatch/dispatch.h>
#import <mach/mach_time.h>
#import <stdlib.h>
#import <string.h>
#import "macos_bridge.h"

static double now_ms(void) {
    static mach_timebase_info_data_t info = {0, 0};
    if (info.denom == 0) {
        mach_timebase_info(&info);
    }
    return (double)mach_absolute_time() * (double)info.numer / (double)info.denom / 1e6;
}

/* Detect silent utterance resets after a long pause (prevents losing earlier clauses). */
static BOOL looks_like_reset(NSString *oldStr, NSString *newStr) {
    if (oldStr.length < 16 || newStr.length == 0) return NO;
    if ((double)newStr.length >= (double)oldStr.length * 0.5) return NO;
    NSArray<NSString *> *oldWords = [oldStr componentsSeparatedByCharactersInSet:[NSCharacterSet whitespaceCharacterSet]];
    NSArray<NSString *> *newWords = [newStr componentsSeparatedByCharactersInSet:[NSCharacterSet whitespaceCharacterSet]];
    NSMutableArray<NSString *> *ow = [NSMutableArray array];
    NSMutableArray<NSString *> *nw = [NSMutableArray array];
    for (NSString *w in oldWords) if (w.length > 0) [ow addObject:w];
    for (NSString *w in newWords) if (w.length > 0) [nw addObject:w];
    if (ow.count < 4 || nw.count == 0) return NO;
    NSCharacterSet *punct = [NSCharacterSet punctuationCharacterSet];
    NSString *a = [[ow[0] lowercaseString] stringByTrimmingCharactersInSet:punct];
    NSString *b = [[nw[0] lowercaseString] stringByTrimmingCharactersInSet:punct];
    return ![a isEqualToString:b];
}

static NSArray<NSString *> *copy_c_strings(const char *const *strs, int32_t count) {
    if (!strs || count <= 0) return @[];
    int32_t capped = count > 100 ? 100 : count; /* Apple hard cap = 100 */
    NSMutableArray<NSString *> *arr = [NSMutableArray arrayWithCapacity:(NSUInteger)capped];
    for (int32_t i = 0; i < capped; i++) {
        if (strs[i]) {
            NSString *s = [NSString stringWithUTF8String:strs[i]];
            if (s.length > 0) [arr addObject:s];
        }
    }
    return arr;
}

@interface FFSpeechSessionObj : NSObject
@property (nonatomic, strong) SFSpeechRecognizer *recognizer;
@property (nonatomic, strong) NSLock *lock;
@property (nonatomic, strong) SFSpeechAudioBufferRecognitionRequest *request;
@property (nonatomic, strong) SFSpeechRecognitionTask *task;
@property (nonatomic, strong) AVAudioFormat *format;
@property (nonatomic, strong) NSMutableArray<NSString *> *segments;
@property (nonatomic, copy) NSString *latest;
@property (nonatomic, copy) NSArray<NSString *> *contextStrings;
@property (nonatomic, strong) NSMutableArray<AVAudioPCMBuffer *> *pendingBuffers;
@property (nonatomic, assign) BOOL awaitingContext;
@property (nonatomic, assign) BOOL stopping;
@property (nonatomic, assign) BOOL cancelled;
@property (nonatomic, assign) BOOL endedSilent;
@property (nonatomic, assign) int32_t resets;
@property (nonatomic, assign) int32_t restarts;
@property (nonatomic, assign) int64_t framesFed;
@property (nonatomic, copy) NSString *lastError;
@property (nonatomic, strong) dispatch_semaphore_t finalisedSem;
@end

@implementation FFSpeechSessionObj

- (instancetype)initWithRecognizer:(SFSpeechRecognizer *)rec sampleRate:(int32_t)rate {
    self = [super init];
    if (!self) return nil;
    _recognizer = rec;
    _lock = [[NSLock alloc] init];
    _format = [[AVAudioFormat alloc] initStandardFormatWithSampleRate:(double)rate channels:1];
    _segments = [NSMutableArray array];
    _latest = @"";
    _contextStrings = @[];
    _pendingBuffers = [NSMutableArray array];
    _finalisedSem = dispatch_semaphore_create(0);
    return self;
}

/* Must be called with _lock held */
- (void)beginRequestLocked {
    SFSpeechAudioBufferRecognitionRequest *req = [[SFSpeechAudioBufferRecognitionRequest alloc] init];
    req.requiresOnDeviceRecognition = YES;
    req.taskHint = SFSpeechRecognitionTaskHintDictation;
    req.addsPunctuation = YES;
    req.shouldReportPartialResults = YES;
    if (self.contextStrings.count > 0) {
        req.contextualStrings = self.contextStrings;
    }
    self.request = req;

    __weak typeof(self) weakSelf = self;
    self.task = [self.recognizer recognitionTaskWithRequest:req
                                              resultHandler:^(SFSpeechRecognitionResult *result, NSError *error) {
        __strong typeof(self) s = weakSelf;
        if (!s) return;
        [s handleRequest:req result:result error:error];
    }];
}

- (void)handleRequest:(SFSpeechAudioBufferRecognitionRequest *)req
               result:(SFSpeechRecognitionResult *)result
                error:(NSError *)error {
    [self.lock lock];
    if (req != self.request || self.cancelled) {
        [self.lock unlock];
        return;
    }

    if (result) {
        NSString *text = result.bestTranscription.formattedString ?: @"";
        if (!result.isFinal && looks_like_reset(self.latest, text)) {
            [self.segments addObject:self.latest];
            self.resets += 1;
        }
        self.latest = text;
        if (!result.isFinal) {
            [self.lock unlock];
            return;
        }
        if (self.latest.length > 0) {
            [self.segments addObject:self.latest];
        }
        self.latest = @"";
        if (self.stopping) {
            self.request = nil;
            [self.lock unlock];
            dispatch_semaphore_signal(self.finalisedSem);
            return;
        } else {
            self.restarts += 1;
            [self beginRequestLocked];
            [self.lock unlock];
            return;
        }
    }

    if (error) {
        if (self.latest.length > 0) {
            [self.segments addObject:self.latest];
        }
        self.latest = @"";
        NSString *desc = error.localizedDescription ?: @"unknown error";
        if ([desc rangeOfString:@"No speech" options:NSCaseInsensitiveSearch].location != NSNotFound) {
            self.endedSilent = YES;
        }
        if (self.stopping) {
            self.request = nil;
            [self.lock unlock];
            dispatch_semaphore_signal(self.finalisedSem);
            return;
        }
        self.lastError = desc;
        self.restarts += 1;
        if (self.restarts <= 5) {
            [self beginRequestLocked];
        } else {
            self.request = nil;
        }
    }
    [self.lock unlock];
}

- (void)applyContext:(NSArray<NSString *> *)strings {
    [self.lock lock];
    if (!self.awaitingContext || self.cancelled) {
        [self.lock unlock];
        return;
    }
    self.awaitingContext = NO;
    if (strings.count > 0) {
        self.contextStrings = strings;
    }
    [self beginRequestLocked];
    NSArray<AVAudioPCMBuffer *> *queued = [self.pendingBuffers copy];
    [self.pendingBuffers removeAllObjects];
    SFSpeechAudioBufferRecognitionRequest *req = self.request;
    [self.lock unlock];

    for (AVAudioPCMBuffer *buf in queued) {
        [req appendAudioPCMBuffer:buf];
    }
}

- (void)pushFloatPCM:(const float *)samples count:(int32_t)count {
    if (!samples || count <= 0 || !self.format) return;
    AVAudioPCMBuffer *buf = [[AVAudioPCMBuffer alloc] initWithPCMFormat:self.format
                                                          frameCapacity:(AVAudioFrameCount)count];
    if (!buf || !buf.floatChannelData) return;
    buf.frameLength = (AVAudioFrameCount)count;
    memcpy(buf.floatChannelData[0], samples, (size_t)count * sizeof(float));

    [self.lock lock];
    if (self.cancelled || self.stopping) {
        [self.lock unlock];
        return;
    }
    self.framesFed += count;
    if (self.awaitingContext) {
        [self.pendingBuffers addObject:buf];
        [self.lock unlock];
        return;
    }
    SFSpeechAudioBufferRecognitionRequest *req = self.request;
    [self.lock unlock];

    if (req) {
        [req appendAudioPCMBuffer:buf];
    }
}

- (NSString *)joinedTextLocked {
    NSMutableArray<NSString *> *parts = [self.segments mutableCopy];
    if (self.latest.length > 0) [parts addObject:self.latest];
    NSString *joined = [parts componentsJoinedByString:@" "];
    return [joined stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
}

- (NSString *)currentPartial {
    [self.lock lock];
    NSString *t = [self joinedTextLocked];
    [self.lock unlock];
    return t;
}

- (FFSpeechResult)stopWithTimeout:(double)timeout_s {
    /* Flush any pending context wait immediately. */
    [self applyContext:@[]];

    [self.lock lock];
    self.stopping = YES;
    SFSpeechAudioBufferRecognitionRequest *req = self.request;
    [self.lock unlock];

    double t0 = now_ms();
    if (req) {
        [req endAudio];
        int64_t ns = (int64_t)(timeout_s > 0.1 ? timeout_s * 1e9 : 3.0 * 1e9);
        dispatch_semaphore_wait(self.finalisedSem, dispatch_time(DISPATCH_TIME_NOW, ns));
    }
    double finalize_ms = now_ms() - t0;

    [self.lock lock];
    NSString *finalText = [self joinedTextLocked];
    int32_t resets = self.resets;
    int64_t frames = self.framesFed;
    BOOL silent = self.endedSilent;
    NSString *err = self.lastError;
    SFSpeechRecognitionTask *task = self.task;
    self.task = nil;
    self.request = nil;
    [self.lock unlock];

    [task finish];

    FFSpeechResult out;
    memset(&out, 0, sizeof(out));
    out.text = strdup([finalText UTF8String]);
    out.finalize_ms = finalize_ms;
    out.resets = resets;
    if (finalText.length > 0) {
        out.status = 0;
    } else if (frames == 0) {
        out.status = 2;
        out.error = strdup("no audio frames");
    } else if (silent || err == nil) {
        out.status = 1;
    } else {
        out.status = 2;
        out.error = strdup([err UTF8String]);
    }
    return out;
}

- (void)cancel {
    [self.lock lock];
    self.cancelled = YES;
    self.stopping = YES;
    self.awaitingContext = NO;
    [self.pendingBuffers removeAllObjects];
    SFSpeechRecognitionTask *task = self.task;
    self.task = nil;
    self.request = nil;
    [self.lock unlock];

    [task cancel];
    dispatch_semaphore_signal(self.finalisedSem);
}

@end

struct FFSpeechEngine {
    void *recognizer_retained;
    void *session_retained;
    void *lock_retained;
};

FFSpeechEngine *ff_speech_create(const char *locale_cstr) {
    @autoreleasepool {
        NSString *locId = (locale_cstr && locale_cstr[0])
            ? [NSString stringWithUTF8String:locale_cstr]
            : @"en-US";
        NSLocale *locale = [NSLocale localeWithLocaleIdentifier:locId];
        SFSpeechRecognizer *rec = [[SFSpeechRecognizer alloc] initWithLocale:locale];
        if (!rec) return NULL;
        rec.queue = [[NSOperationQueue alloc] init];
        rec.queue.maxConcurrentOperationCount = 1;

        FFSpeechEngine *eng = (FFSpeechEngine *)calloc(1, sizeof(FFSpeechEngine));
        if (!eng) return NULL;
        eng->recognizer_retained = (void *)CFBridgingRetain(rec);
        eng->lock_retained = (void *)CFBridgingRetain([[NSLock alloc] init]);
        return eng;
    }
}

void ff_speech_destroy(FFSpeechEngine *eng) {
    if (!eng) return;
    ff_speech_cancel_session(eng);
    @autoreleasepool {
        if (eng->recognizer_retained) {
            (void)(__bridge_transfer id)eng->recognizer_retained;
            eng->recognizer_retained = NULL;
        }
        if (eng->lock_retained) {
            (void)(__bridge_transfer id)eng->lock_retained;
            eng->lock_retained = NULL;
        }
        free(eng);
    }
}

int32_t ff_speech_auth_status(FFSpeechEngine *eng) {
    @autoreleasepool {
        SFSpeechRecognizerAuthorizationStatus st = [SFSpeechRecognizer authorizationStatus];
        if (st == SFSpeechRecognizerAuthorizationStatusNotDetermined) return 0;
        if (st != SFSpeechRecognizerAuthorizationStatusAuthorized) return -1;
        if (eng && eng->recognizer_retained) {
            SFSpeechRecognizer *rec = (__bridge SFSpeechRecognizer *)eng->recognizer_retained;
            if (!rec.supportsOnDeviceRecognition) return -2;
        }
        return 1;
    }
}

int32_t ff_speech_request_auth(void) {
    @autoreleasepool {
        /* macOS TCC sends SIGABRT if requestAuthorization is called from a bare CLI
         * binary that lacks NSSpeechRecognitionUsageDescription in Info.plist. */
        id desc = [[NSBundle mainBundle] objectForInfoDictionaryKey:@"NSSpeechRecognitionUsageDescription"];
        if (!desc) {
            return -3;
        }
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        __block SFSpeechRecognizerAuthorizationStatus out = SFSpeechRecognizerAuthorizationStatusDenied;
        [SFSpeechRecognizer requestAuthorization:^(SFSpeechRecognizerAuthorizationStatus status) {
            out = status;
            dispatch_semaphore_signal(sem);
        }];
        dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(30.0 * 1e9)));
        return (out == SFSpeechRecognizerAuthorizationStatusAuthorized) ? 1 : -1;
    }
}

double ff_speech_warmup(FFSpeechEngine *eng) {
    if (!eng || !eng->recognizer_retained) return -1.0;
    @autoreleasepool {
        SFSpeechRecognizer *rec = (__bridge SFSpeechRecognizer *)eng->recognizer_retained;
        if (!rec.supportsOnDeviceRecognition) return -1.0;
        double t0 = now_ms();
        SFSpeechAudioBufferRecognitionRequest *req = [[SFSpeechAudioBufferRecognitionRequest alloc] init];
        req.requiresOnDeviceRecognition = YES;
        req.shouldReportPartialResults = NO;
        AVAudioFormat *fmt = [[AVAudioFormat alloc] initStandardFormatWithSampleRate:16000.0 channels:1];
        AVAudioPCMBuffer *buf = [[AVAudioPCMBuffer alloc] initWithPCMFormat:fmt frameCapacity:4800];
        if (buf) {
            buf.frameLength = 4800;
            memset(buf.floatChannelData[0], 0, 4800 * sizeof(float));
            [req appendAudioPCMBuffer:buf];
        }
        [req endAudio];

        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        SFSpeechRecognitionTask *task = [rec recognitionTaskWithRequest:req
                                                          resultHandler:^(SFSpeechRecognitionResult *r, NSError *e) {
            if (e || r.isFinal) {
                dispatch_semaphore_signal(sem);
            }
        }];
        dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(10.0 * 1e9)));
        [task finish];
        return now_ms() - t0;
    }
}

int32_t ff_speech_start_session(FFSpeechEngine *eng,
                                int32_t sample_rate,
                                const char *const *context_strings,
                                int32_t context_count,
                                int32_t await_context) {
    if (!eng || !eng->recognizer_retained) return 0;
    @autoreleasepool {
        SFSpeechRecognizer *rec = (__bridge SFSpeechRecognizer *)eng->recognizer_retained;
        if (!rec.supportsOnDeviceRecognition) return 0;

        NSLock *lock = (__bridge NSLock *)eng->lock_retained;
        [lock lock];
        if (eng->session_retained) {
            FFSpeechSessionObj *old = (__bridge_transfer FFSpeechSessionObj *)eng->session_retained;
            eng->session_retained = NULL;
            [old cancel];
        }

        FFSpeechSessionObj *sess = [[FFSpeechSessionObj alloc] initWithRecognizer:rec sampleRate:sample_rate];
        NSArray<NSString *> *ctx = copy_c_strings(context_strings, context_count);
        if (ctx.count > 0) {
            sess.contextStrings = ctx;
        }
        if (await_context && ctx.count == 0) {
            sess.awaitingContext = YES;
            __weak FFSpeechSessionObj *weakSess = sess;
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(80 * NSEC_PER_MSEC)),
                           dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
                [weakSess applyContext:@[]];
            });
        } else {
            [sess.lock lock];
            [sess beginRequestLocked];
            [sess.lock unlock];
        }

        eng->session_retained = (void *)CFBridgingRetain(sess);
        [lock unlock];
        return 1;
    }
}

void ff_speech_apply_context(FFSpeechEngine *eng,
                             const char *const *context_strings,
                             int32_t context_count) {
    if (!eng) return;
    @autoreleasepool {
        NSLock *lock = (__bridge NSLock *)eng->lock_retained;
        [lock lock];
        FFSpeechSessionObj *sess = eng->session_retained
            ? (__bridge FFSpeechSessionObj *)eng->session_retained : nil;
        [lock unlock];
        if (sess) {
            [sess applyContext:copy_c_strings(context_strings, context_count)];
        }
    }
}

void ff_speech_push_pcm_f32(FFSpeechEngine *eng, const float *samples, int32_t count) {
    if (!eng || !samples || count <= 0) return;
    @autoreleasepool {
        NSLock *lock = (__bridge NSLock *)eng->lock_retained;
        [lock lock];
        FFSpeechSessionObj *sess = eng->session_retained
            ? (__bridge FFSpeechSessionObj *)eng->session_retained : nil;
        [lock unlock];
        if (sess) {
            [sess pushFloatPCM:samples count:count];
        }
    }
}

char *ff_speech_get_partial(FFSpeechEngine *eng) {
    if (!eng) return NULL;
    @autoreleasepool {
        NSLock *lock = (__bridge NSLock *)eng->lock_retained;
        [lock lock];
        FFSpeechSessionObj *sess = eng->session_retained
            ? (__bridge FFSpeechSessionObj *)eng->session_retained : nil;
        [lock unlock];
        if (!sess) return NULL;
        NSString *p = [sess currentPartial];
        return p.length > 0 ? strdup([p UTF8String]) : NULL;
    }
}

FFSpeechResult ff_speech_stop_session(FFSpeechEngine *eng, double timeout_s) {
    FFSpeechResult empty;
    memset(&empty, 0, sizeof(empty));
    empty.status = 2;
    if (!eng) return empty;
    @autoreleasepool {
        NSLock *lock = (__bridge NSLock *)eng->lock_retained;
        [lock lock];
        FFSpeechSessionObj *sess = eng->session_retained
            ? (__bridge_transfer FFSpeechSessionObj *)eng->session_retained : nil;
        eng->session_retained = NULL;
        [lock unlock];
        if (!sess) return empty;
        return [sess stopWithTimeout:timeout_s];
    }
}

void ff_speech_cancel_session(FFSpeechEngine *eng) {
    if (!eng) return;
    @autoreleasepool {
        NSLock *lock = (__bridge NSLock *)eng->lock_retained;
        [lock lock];
        FFSpeechSessionObj *sess = eng->session_retained
            ? (__bridge_transfer FFSpeechSessionObj *)eng->session_retained : nil;
        eng->session_retained = NULL;
        [lock unlock];
        [sess cancel];
    }
}

FFSpeechResult ff_speech_transcribe_pcm_f32(FFSpeechEngine *eng,
                                            const float *samples,
                                            int32_t count,
                                            int32_t sample_rate,
                                            const char *const *context_strings,
                                            int32_t context_count,
                                            double timeout_s) {
    FFSpeechResult empty;
    memset(&empty, 0, sizeof(empty));
    empty.status = 2;
    if (!eng || !samples || count <= 0) return empty;

    if (!ff_speech_start_session(eng, sample_rate, context_strings, context_count, 0)) {
        empty.error = strdup("speech recognizer not available on-device");
        return empty;
    }
    /* Feed in 4096-sample (~256ms) buffers to mirror real streaming. */
    int32_t offset = 0;
    while (offset < count) {
        int32_t n = (count - offset) > 4096 ? 4096 : (count - offset);
        ff_speech_push_pcm_f32(eng, samples + offset, n);
        offset += n;
    }
    return ff_speech_stop_session(eng, timeout_s);
}

void ff_speech_result_free(FFSpeechResult *res) {
    if (!res) return;
    free(res->text);
    free(res->error);
    res->text = NULL;
    res->error = NULL;
}
