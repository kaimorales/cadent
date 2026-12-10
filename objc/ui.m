#import <Cocoa/Cocoa.h>
#import <QuartzCore/QuartzCore.h>
#import <dispatch/dispatch.h>
#import <math.h>
#import <stdatomic.h>
#import <string.h>
#import "macos_bridge.h"

/* =========================================================================
 * App lifecycle
 * ========================================================================= */

void ff_app_init(void) {
    @autoreleasepool {
        NSApplication *app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyAccessory];
        NSAppearance *dark = [NSAppearance appearanceNamed:NSAppearanceNameDarkAqua];
        if (dark) {
            [app setAppearance:dark];
        }
    }
}

void ff_app_run(void) {
    @autoreleasepool {
        [[NSApplication sharedApplication] run];
    }
}

void ff_app_stop(void) {
    dispatch_async(dispatch_get_main_queue(), ^{
        [[NSApplication sharedApplication] terminate:nil];
    });
}

void ff_dispatch_main(void (*fn)(void *), void *ctx) {
    if (!fn) return;
    dispatch_async_f(dispatch_get_main_queue(), ctx, fn);
}

/* =========================================================================
 * Lock-free RMS level ring for the pill waveform (written on audio RT thread)
 * ========================================================================= */

#define LEVEL_SLOTS 32
static _Atomic uint32_t g_levels[LEVEL_SLOTS];
static _Atomic uint32_t g_level_head = 0;

void ff_overlay_push_level(float rms) {
    if (rms < 0.0f) rms = 0.0f;
    if (rms > 1.0f) rms = 1.0f;
    uint32_t bits = 0;
    memcpy(&bits, &rms, sizeof(bits));
    uint32_t idx = atomic_fetch_add_explicit(&g_level_head, 1, memory_order_relaxed) % LEVEL_SLOTS;
    atomic_store_explicit(&g_levels[idx], bits, memory_order_relaxed);
}

static void reset_levels(void) {
    for (int i = 0; i < LEVEL_SLOTS; i++) {
        atomic_store_explicit(&g_levels[i], 0, memory_order_relaxed);
    }
}

static void snapshot_levels(float *out, int count) {
    uint32_t head = atomic_load_explicit(&g_level_head, memory_order_relaxed);
    for (int i = 0; i < count; i++) {
        uint32_t pos = (head + LEVEL_SLOTS - (uint32_t)(count - i)) % LEVEL_SLOTS;
        uint32_t bits = atomic_load_explicit(&g_levels[pos], memory_order_relaxed);
        float v = 0.0f;
        memcpy(&v, &bits, sizeof(v));
        out[i] = v;
    }
}

/* =========================================================================
 * Floating Pill HUD (NSPanel, non-activating, 0% idle CPU when hidden)
 * ========================================================================= */

typedef enum {
    FFModeHidden = 0,
    FFModeRecording = 1,
    FFModeLatched = 2,
    FFModeWorking = 3,
    FFModeToast = 4,
    FFModeCard = 5,
} FFPillMode;

static const CGFloat COMPACT_W = 104.0, COMPACT_H = 26.0;
static const CGFloat LATCHED_W = 118.0, LATCHED_H = 26.0;
static const CGFloat LATCHED_BTN = 18.0, LATCHED_GAP = 5.0;
static const CGFloat TOAST_W = 268.0, TOAST_H = 50.0;
static const CGFloat CARD_W = 360.0;
static const CGFloat BOTTOM_MARGIN = 68.0, SIDE_MARGIN = 14.0;
static const CGFloat BAR_W = 2.0, BAR_GAP = 2.5;

static void (*g_on_stop)(void) = NULL;
static void (*g_on_cancel)(void) = NULL;
static void (*g_on_copy)(const char *) = NULL;

@interface FFPillView : NSView
@property (nonatomic, assign) FFPillMode mode;
@property (nonatomic, assign) BOOL vertical;
@property (nonatomic, assign) double phase;
@property (nonatomic, copy) NSString *toastTitle;
@property (nonatomic, copy) NSString *toastSub;
@property (nonatomic, copy) NSString *cardText;
@property (nonatomic, assign) NSRect cancelRect;
@property (nonatomic, assign) NSRect stopRect;
@property (nonatomic, assign) NSRect copyRect;
@property (nonatomic, assign) NSRect closeRect;
@property (nonatomic, assign) int hotTarget;     /* 0=none, 1=cancel, 2=stop, 3=copy, 4=close */
@property (nonatomic, assign) int pressedTarget;
@property (nonatomic, copy) void (^onCloseCard)(void);
@end

@implementation FFPillView

- (BOOL)acceptsFirstMouse:(NSEvent *)event {
    (void)event;
    return YES;
}

- (void)updateTrackingAreas {
    [super updateTrackingAreas];
    for (NSTrackingArea *a in [self.trackingAreas copy]) {
        [self removeTrackingArea:a];
    }
    NSTrackingAreaOptions opts = NSTrackingMouseEnteredAndExited | NSTrackingMouseMoved
                               | NSTrackingActiveAlways | NSTrackingInVisibleRect;
    [self addTrackingArea:[[NSTrackingArea alloc] initWithRect:self.bounds options:opts owner:self userInfo:nil]];
}

- (NSPoint)logicalPoint:(NSEvent *)event {
    NSPoint p = [self convertPoint:event.locationInWindow fromView:nil];
    if (self.vertical && self.mode != FFModeToast && self.mode != FFModeCard) {
        return NSMakePoint(self.bounds.size.height - p.y, p.x);
    }
    return p;
}

- (int)hitTarget:(NSPoint)p {
    if (self.mode == FFModeLatched) {
        if (NSPointInRect(p, self.stopRect)) return 2;
        if (NSPointInRect(p, self.cancelRect)) return 1;
    } else if (self.mode == FFModeCard) {
        if (NSPointInRect(p, self.copyRect)) return 3;
        if (NSPointInRect(p, self.closeRect)) return 4;
    }
    return 0;
}

- (void)mouseMoved:(NSEvent *)event {
    int h = [self hitTarget:[self logicalPoint:event]];
    if (h != self.hotTarget) {
        self.hotTarget = h;
        [self setNeedsDisplay:YES];
    }
}

- (void)mouseExited:(NSEvent *)event {
    (void)event;
    if (self.hotTarget != 0) {
        self.hotTarget = 0;
        [self setNeedsDisplay:YES];
    }
}

- (void)mouseDown:(NSEvent *)event {
    self.pressedTarget = [self hitTarget:[self logicalPoint:event]];
    if (self.pressedTarget != 0) [self setNeedsDisplay:YES];
}

- (void)mouseDragged:(NSEvent *)event {
    int inside = [self hitTarget:[self logicalPoint:event]];
    int nextHot = (inside == self.pressedTarget) ? self.pressedTarget : 0;
    if (nextHot != self.hotTarget) {
        self.hotTarget = nextHot;
        [self setNeedsDisplay:YES];
    }
}

- (void)mouseUp:(NSEvent *)event {
    int target = self.pressedTarget;
    self.pressedTarget = 0;
    if (target == 0) return;
    int inside = [self hitTarget:[self logicalPoint:event]];
    [self setNeedsDisplay:YES];
    if (inside != target) return;

    if (target == 2 && g_on_stop) g_on_stop();
    else if (target == 1 && g_on_cancel) g_on_cancel();
    else if (target == 3 && g_on_copy && self.cardText) g_on_copy([self.cardText UTF8String]);
    else if (target == 4 && self.onCloseCard) self.onCloseCard();
}

- (void)drawWaveformInRect:(NSRect)r maxH:(CGFloat)maxH {
    int count = (int)((r.size.width * 0.64) / (BAR_W + BAR_GAP));
    if (count < 3) count = 3;
    if (count > LEVEL_SLOTS) count = LEVEL_SLOTS;
    float levels[LEVEL_SLOTS];
    snapshot_levels(levels, count);

    CGFloat totalW = count * BAR_W + (count - 1) * BAR_GAP;
    CGFloat x = r.origin.x + (r.size.width - totalW) * 0.5;
    CGFloat midY = r.origin.y + r.size.height * 0.5;

    [[NSColor colorWithCalibratedWhite:1.0 alpha:0.90] set];
    for (int i = 0; i < count; i++) {
        double floorWave = 0.14 + 0.07 * sin(self.phase * 1.4 - (double)i * 0.42);
        double amp = fmax((double)levels[i], floorWave);
        CGFloat h = (CGFloat)fmin(fmax(2.0, amp * maxH * 2.0), maxH * 2.0);
        NSBezierPath *bar = [NSBezierPath bezierPathWithRoundedRect:NSMakeRect(x, midY - h * 0.5, BAR_W, h)
                                                            xRadius:BAR_W * 0.5 yRadius:BAR_W * 0.5];
        [bar fill];
        x += BAR_W + BAR_GAP;
    }
}

- (void)drawGlyphButton:(NSRect)r isTick:(BOOL)isTick hot:(BOOL)hot pressed:(BOOL)pressed {
    if (isTick) {
        CGFloat a = pressed ? 0.72 : (hot ? 1.0 : 0.90);
        [[NSColor colorWithCalibratedWhite:1.0 alpha:a] set];
    } else {
        CGFloat a = pressed ? 0.38 : (hot ? 0.30 : 0.22);
        [[NSColor colorWithCalibratedWhite:1.0 alpha:a] set];
    }
    [[NSBezierPath bezierPathWithOvalInRect:r] fill];

    CGFloat cx = NSMidX(r), cy = NSMidY(r), arm = r.size.width * 0.24;
    if (self.vertical) {
        [NSGraphicsContext saveGraphicsState];
        NSAffineTransform *t = [NSAffineTransform transform];
        [t translateXBy:cx yBy:cy];
        [t rotateByDegrees:90.0];
        [t translateXBy:-cx yBy:-cy];
        [t concat];
    }
    NSBezierPath *p = [NSBezierPath bezierPath];
    if (!isTick) {
        [p moveToPoint:NSMakePoint(cx - arm, cy - arm)];
        [p lineToPoint:NSMakePoint(cx + arm, cy + arm)];
        [p moveToPoint:NSMakePoint(cx - arm, cy + arm)];
        [p lineToPoint:NSMakePoint(cx + arm, cy - arm)];
        [[NSColor colorWithCalibratedWhite:1.0 alpha:0.94] set];
    } else {
        [p moveToPoint:NSMakePoint(cx - arm, cy + arm * 0.1)];
        [p lineToPoint:NSMakePoint(cx - arm * 0.2, cy - arm * 0.75)];
        [p lineToPoint:NSMakePoint(cx + arm, cy + arm * 0.8)];
        [[NSColor colorWithCalibratedWhite:0.06 alpha:0.96] set];
    }
    p.lineWidth = 1.6;
    p.lineCapStyle = NSLineCapStyleRound;
    p.lineJoinStyle = NSLineJoinStyleRound;
    [p stroke];
    if (self.vertical) [NSGraphicsContext restoreGraphicsState];
}

- (void)drawBodyInRect:(NSRect)b {
    if (self.mode == FFModeRecording) {
        [self drawWaveformInRect:b maxH:b.size.height * 0.44];
    } else if (self.mode == FFModeLatched) {
        CGFloat inset = (b.size.height - LATCHED_BTN) * 0.5;
        self.cancelRect = NSMakeRect(inset, inset, LATCHED_BTN, LATCHED_BTN);
        self.stopRect = NSMakeRect(b.size.width - inset - LATCHED_BTN, inset, LATCHED_BTN, LATCHED_BTN);
        [self drawGlyphButton:self.cancelRect isTick:NO hot:(self.hotTarget == 1) pressed:(self.pressedTarget == 1)];
        [self drawGlyphButton:self.stopRect isTick:YES hot:(self.hotTarget == 2) pressed:(self.pressedTarget == 2)];
        CGFloat left = NSMaxX(self.cancelRect) + LATCHED_GAP;
        CGFloat w = NSMinX(self.stopRect) - LATCHED_GAP - left;
        [self drawWaveformInRect:NSMakeRect(left, 0, w, b.size.height) maxH:b.size.height * 0.36];
    } else if (self.mode == FFModeWorking) {
        CGFloat cx = b.size.width * 0.5, cy = b.size.height * 0.5;
        for (int i = 0; i < 3; i++) {
            double a = 0.25 + 0.65 * (0.5 + 0.5 * sin(self.phase * 2.4 - (double)i * 1.1));
            [[NSColor colorWithCalibratedWhite:1.0 alpha:(CGFloat)a] set];
            CGFloat x = cx + (i - 1) * 9.0;
            [[NSBezierPath bezierPathWithOvalInRect:NSMakeRect(x - 2.0, cy - 2.0, 4.0, 4.0)] fill];
        }
    } else if (self.mode == FFModeToast) {
        NSDictionary *tAttrs = @{
            NSFontAttributeName: [NSFont boldSystemFontOfSize:12.0],
            NSForegroundColorAttributeName: [NSColor colorWithCalibratedWhite:1.0 alpha:0.95],
        };
        NSDictionary *sAttrs = @{
            NSFontAttributeName: [NSFont systemFontOfSize:10.5],
            NSForegroundColorAttributeName: [NSColor colorWithCalibratedWhite:1.0 alpha:0.70],
        };
        if (self.toastSub.length > 0) {
            [self.toastTitle drawAtPoint:NSMakePoint(16, b.size.height - 22) withAttributes:tAttrs];
            [self.toastSub drawAtPoint:NSMakePoint(16, b.size.height - 38) withAttributes:sAttrs];
        } else {
            [self.toastTitle drawAtPoint:NSMakePoint(16, b.size.height * 0.5 - 7) withAttributes:tAttrs];
        }
    } else if (self.mode == FFModeCard) {
        CGFloat w = b.size.width, h = b.size.height;
        self.closeRect = NSMakeRect(w - 36, h - 36, 22, 22);
        [[NSColor colorWithCalibratedWhite:1.0 alpha:(self.hotTarget == 4 ? 0.45 : 0.22)] set];
        [[NSBezierPath bezierPathWithOvalInRect:self.closeRect] fill];
        CGFloat cx = NSMidX(self.closeRect), cy = NSMidY(self.closeRect);
        NSBezierPath *x = [NSBezierPath bezierPath];
        [x moveToPoint:NSMakePoint(cx - 4, cy - 4)]; [x lineToPoint:NSMakePoint(cx + 4, cy + 4)];
        [x moveToPoint:NSMakePoint(cx - 4, cy + 4)]; [x lineToPoint:NSMakePoint(cx + 4, cy - 4)];
        x.lineWidth = 1.5; x.lineCapStyle = NSLineCapStyleRound;
        [[NSColor whiteColor] set];
        [x stroke];

        NSDictionary *hintAttrs = @{
            NSFontAttributeName: [NSFont systemFontOfSize:11.0],
            NSForegroundColorAttributeName: [NSColor colorWithCalibratedWhite:1.0 alpha:0.50],
        };
        [@"No text box focused" drawAtPoint:NSMakePoint(16, h - 30) withAttributes:hintAttrs];

        NSMutableParagraphStyle *ps = [[NSMutableParagraphStyle alloc] init];
        ps.lineBreakMode = NSLineBreakByWordWrapping;
        ps.lineSpacing = 2.0;
        NSDictionary *bodyAttrs = @{
            NSFontAttributeName: [NSFont systemFontOfSize:14.0],
            NSForegroundColorAttributeName: [NSColor colorWithCalibratedWhite:1.0 alpha:0.92],
            NSParagraphStyleAttributeName: ps,
        };
        [self.cardText drawInRect:NSMakeRect(16, 48, w - 32, h - 92) withAttributes:bodyAttrs];

        self.copyRect = NSMakeRect(w - 82, 10, 68, 28);
        CGFloat bg = (self.pressedTarget == 3) ? 0.34 : (self.hotTarget == 3 ? 0.26 : 0.16);
        [[NSColor colorWithCalibratedWhite:1.0 alpha:bg] set];
        [[NSBezierPath bezierPathWithRoundedRect:self.copyRect xRadius:8 yRadius:8] fill];
        NSDictionary *btnAttrs = @{
            NSFontAttributeName: [NSFont systemFontOfSize:12.0 weight:NSFontWeightMedium],
            NSForegroundColorAttributeName: [NSColor whiteColor],
        };
        NSSize sz = [@"Copy" sizeWithAttributes:btnAttrs];
        [@"Copy" drawAtPoint:NSMakePoint(NSMidX(self.copyRect) - sz.width * 0.5,
                                         NSMidY(self.copyRect) - sz.height * 0.5)
              withAttributes:btnAttrs];
    }
}

- (void)drawRect:(NSRect)dirtyRect {
    (void)dirtyRect;
    NSRect b = self.bounds;
    CGFloat r = fmin(fmin(b.size.width, b.size.height) * 0.5, 22.0);
    [[NSColor colorWithCalibratedWhite:0.04 alpha:0.94] set];
    [[NSBezierPath bezierPathWithRoundedRect:b xRadius:r yRadius:r] fill];
    NSBezierPath *edge = [NSBezierPath bezierPathWithRoundedRect:NSInsetRect(b, 0.5, 0.5)
                                                         xRadius:r - 0.5 yRadius:r - 0.5];
    edge.lineWidth = 1.0;
    [[NSColor colorWithCalibratedWhite:1.0 alpha:0.20] set];
    [edge stroke];

    if (self.vertical && self.mode != FFModeToast && self.mode != FFModeCard) {
        [NSGraphicsContext saveGraphicsState];
        NSAffineTransform *t = [NSAffineTransform transform];
        [t translateXBy:0.0 yBy:b.size.height];
        [t rotateByDegrees:-90.0];
        [t concat];
        [self drawBodyInRect:NSMakeRect(0, 0, b.size.height, b.size.width)];
        [NSGraphicsContext restoreGraphicsState];
    } else {
        [self drawBodyInRect:b];
    }
}

@end

@interface FFOverlayController : NSObject
@property (nonatomic, strong) NSPanel *panel;
@property (nonatomic, strong) FFPillView *view;
@property (nonatomic, strong) NSTimer *timer;
@property (nonatomic, assign) int32_t position;
@property (nonatomic, assign) BOOL hiding;
@property (nonatomic, assign) uint64_t dismissSerial;
@end

static FFOverlayController *g_overlay = nil;

@implementation FFOverlayController

- (instancetype)init {
    self = [super init];
    if (!self) return nil;
    _position = 0;
    [self ensureBuilt:COMPACT_W height:COMPACT_H];
    return self;
}

- (NSSize)sizeForWidth:(CGFloat)w height:(CGFloat)h allowVertical:(BOOL)allowV {
    if (allowV && (self.position == 1 || self.position == 2)) {
        return NSMakeSize(h, w);
    }
    return NSMakeSize(w, h);
}

- (NSRect)targetRectForSize:(NSSize)sz {
    NSPoint mouse = [NSEvent mouseLocation];
    NSScreen *screen = nil;
    for (NSScreen *s in [NSScreen screens]) {
        if (NSPointInRect(mouse, s.frame)) {
            screen = s;
            break;
        }
    }
    if (!screen) screen = [NSScreen mainScreen];
    if (self.position == 1 || self.position == 2) {
        NSRect f = screen.visibleFrame;
        CGFloat x = (self.position == 1)
            ? (f.origin.x + SIDE_MARGIN)
            : (f.origin.x + f.size.width - sz.width - SIDE_MARGIN);
        return NSMakeRect(x, f.origin.y + (f.size.height - sz.height) * 0.5, sz.width, sz.height);
    }
    NSRect f = screen.frame;
    return NSMakeRect(f.origin.x + (f.size.width - sz.width) * 0.5,
                      f.origin.y + BOTTOM_MARGIN, sz.width, sz.height);
}

- (void)ensureBuilt:(CGFloat)w height:(CGFloat)h {
    if (self.panel) return;
    NSRect r = [self targetRectForSize:NSMakeSize(w, h)];
    NSPanel *p = [[NSPanel alloc] initWithContentRect:r
                                            styleMask:NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel
                                              backing:NSBackingStoreBuffered
                                                defer:NO];
    p.opaque = NO;
    p.backgroundColor = [NSColor clearColor];
    p.level = NSStatusWindowLevel;
    p.hasShadow = YES;
    p.ignoresMouseEvents = YES;
    p.acceptsMouseMovedEvents = YES;
    p.collectionBehavior = NSWindowCollectionBehaviorCanJoinAllSpaces
                         | NSWindowCollectionBehaviorStationary
                         | NSWindowCollectionBehaviorFullScreenAuxiliary;

    FFPillView *v = [[FFPillView alloc] initWithFrame:NSMakeRect(0, 0, w, h)];
    v.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    __weak typeof(self) weakSelf = self;
    v.onCloseCard = ^{ [weakSelf hidePanel]; };
    p.contentView = v;

    self.panel = p;
    self.view = v;
}

- (void)startAnimTimer {
    if (self.timer) return;
    self.timer = [NSTimer scheduledTimerWithTimeInterval:(1.0 / 60.0)
                                                  target:self
                                                selector:@selector(onTick:)
                                                userInfo:nil
                                                 repeats:YES];
    [[NSRunLoop mainRunLoop] addTimer:self.timer forMode:NSRunLoopCommonModes];
}

- (void)stopAnimTimer {
    if (self.timer) {
        [self.timer invalidate];
        self.timer = nil;
    }
}

- (void)onTick:(NSTimer *)t {
    (void)t;
    self.view.phase += 0.08;
    [self.view setNeedsDisplay:YES];
}

- (void)appearWithSize:(NSSize)sz {
    NSRect target = [self targetRectForSize:sz];
    self.hiding = NO;
    if (self.panel.isVisible) {
        [NSAnimationContext runAnimationGroup:^(NSAnimationContext *ctx) {
            ctx.duration = 0.14;
            self.panel.animator.alphaValue = 1.0;
            [self.panel.animator setFrame:target display:YES];
        }];
        return;
    }
    CGFloat dx = (self.position == 1) ? -8.0 : (self.position == 2 ? 8.0 : 0.0);
    CGFloat dy = (dx == 0.0) ? -8.0 : 0.0;
    NSRect start = NSMakeRect(target.origin.x + dx, target.origin.y + dy, sz.width, sz.height);
    [self.panel setFrame:start display:NO];
    self.panel.alphaValue = 0.0;
    [self.panel orderFrontRegardless];
    [NSAnimationContext runAnimationGroup:^(NSAnimationContext *ctx) {
        ctx.duration = 0.13;
        self.panel.animator.alphaValue = 1.0;
        [self.panel.animator setFrame:target display:YES];
    }];
}

- (void)hidePanel {
    self.view.hotTarget = 0;
    self.view.pressedTarget = 0;
    if (!self.panel || !self.panel.isVisible) {
        [self stopAnimTimer];
        return;
    }
    self.panel.ignoresMouseEvents = YES;
    self.hiding = YES;
    [NSAnimationContext runAnimationGroup:^(NSAnimationContext *ctx) {
        ctx.duration = 0.10;
        self.panel.animator.alphaValue = 0.0;
    } completionHandler:^{
        if (!self.hiding) return;
        self.hiding = NO;
        [self.panel orderOut:nil];
        self.panel.alphaValue = 1.0;
        [self stopAnimTimer];
    }];
}

@end

void ff_overlay_init(void (*on_stop)(void),
                     void (*on_cancel)(void),
                     void (*on_copy)(const char *text)) {
    g_on_stop = on_stop;
    g_on_cancel = on_cancel;
    g_on_copy = on_copy;
    dispatch_async(dispatch_get_main_queue(), ^{
        if (!g_overlay) g_overlay = [[FFOverlayController alloc] init];
    });
}

void ff_overlay_set_position(int32_t pos) {
    dispatch_async(dispatch_get_main_queue(), ^{
        if (!g_overlay) g_overlay = [[FFOverlayController alloc] init];
        g_overlay.position = (pos >= 0 && pos <= 2) ? pos : 0;
        /* Deliberately does NOT start any timer while hidden. */
    });
}

void ff_overlay_show_recording(void) {
    reset_levels();
    dispatch_async(dispatch_get_main_queue(), ^{
        if (!g_overlay) g_overlay = [[FFOverlayController alloc] init];
        NSSize sz = [g_overlay sizeForWidth:COMPACT_W height:COMPACT_H allowVertical:YES];
        g_overlay.panel.ignoresMouseEvents = YES;
        g_overlay.view.vertical = (sz.width < sz.height);
        g_overlay.view.mode = FFModeRecording;
        [g_overlay appearWithSize:sz];
        [g_overlay startAnimTimer];
    });
}

void ff_overlay_show_latched(void) {
    dispatch_async(dispatch_get_main_queue(), ^{
        if (!g_overlay) g_overlay = [[FFOverlayController alloc] init];
        NSSize sz = [g_overlay sizeForWidth:LATCHED_W height:LATCHED_H allowVertical:YES];
        g_overlay.panel.ignoresMouseEvents = NO;
        g_overlay.view.vertical = (sz.width < sz.height);
        g_overlay.view.mode = FFModeLatched;
        [g_overlay appearWithSize:sz];
        [g_overlay startAnimTimer];
    });
}

void ff_overlay_show_working(void) {
    dispatch_async(dispatch_get_main_queue(), ^{
        if (!g_overlay) g_overlay = [[FFOverlayController alloc] init];
        NSSize sz = [g_overlay sizeForWidth:COMPACT_W height:COMPACT_H allowVertical:YES];
        g_overlay.panel.ignoresMouseEvents = YES;
        g_overlay.view.vertical = (sz.width < sz.height);
        g_overlay.view.mode = FFModeWorking;
        [g_overlay appearWithSize:sz];
        [g_overlay startAnimTimer];
    });
}

void ff_overlay_show_toast(const char *title, const char *subtitle, double seconds) {
    NSString *t = title ? [NSString stringWithUTF8String:title] : @"";
    NSString *s = subtitle ? [NSString stringWithUTF8String:subtitle] : @"";
    double dur = seconds > 0.1 ? seconds : 2.0;
    dispatch_async(dispatch_get_main_queue(), ^{
        if (!g_overlay) g_overlay = [[FFOverlayController alloc] init];
        g_overlay.panel.ignoresMouseEvents = YES;
        g_overlay.view.vertical = NO;
        g_overlay.view.toastTitle = t;
        g_overlay.view.toastSub = s;
        g_overlay.view.mode = FFModeToast;
        [g_overlay stopAnimTimer];
        [g_overlay appearWithSize:NSMakeSize(TOAST_W, TOAST_H)];
        uint64_t serial = ++g_overlay.dismissSerial;
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(dur * 1e9)),
                       dispatch_get_main_queue(), ^{
            if (g_overlay.dismissSerial == serial && g_overlay.view.mode == FFModeToast) {
                [g_overlay hidePanel];
            }
        });
    });
}

void ff_overlay_show_card(const char *text) {
    NSString *t = text ? [NSString stringWithUTF8String:text] : @"";
    dispatch_async(dispatch_get_main_queue(), ^{
        if (!g_overlay) g_overlay = [[FFOverlayController alloc] init];
        NSMutableParagraphStyle *ps = [[NSMutableParagraphStyle alloc] init];
        ps.lineBreakMode = NSLineBreakByWordWrapping;
        ps.lineSpacing = 2.0;
        NSRect bound = [t boundingRectWithSize:NSMakeSize(CARD_W - 32, 1000.0)
                                       options:NSStringDrawingUsesLineFragmentOrigin
                                    attributes:@{NSFontAttributeName: [NSFont systemFontOfSize:14.0],
                                                 NSParagraphStyleAttributeName: ps}];
        CGFloat textH = fmin(fmax(bound.size.height, 22.0), 96.0);
        CGFloat cardH = round(44.0 + textH + 52.0);
        g_overlay.panel.ignoresMouseEvents = NO;
        g_overlay.view.vertical = NO;
        g_overlay.view.cardText = t;
        g_overlay.view.mode = FFModeCard;
        [g_overlay stopAnimTimer];
        [g_overlay appearWithSize:NSMakeSize(CARD_W, cardH)];
        uint64_t serial = ++g_overlay.dismissSerial;
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(12.0 * 1e9)),
                       dispatch_get_main_queue(), ^{
            if (g_overlay.dismissSerial == serial && g_overlay.view.mode == FFModeCard) {
                [g_overlay hidePanel];
            }
        });
    });
}

void ff_overlay_hide(void) {
    dispatch_async(dispatch_get_main_queue(), ^{
        if (g_overlay) {
            g_overlay.dismissSerial++;
            [g_overlay hidePanel];
        }
    });
}

/* =========================================================================
 * Menu Bar (NSStatusItem + SF Symbols, zero PNG files, zero rumps leaks)
 * ========================================================================= */

@interface FFMenuController : NSObject
@property (nonatomic, strong) NSStatusItem *statusItem;
@property (nonatomic, strong) NSMenuItem *statusRow;
@property (nonatomic, strong) NSMenuItem *statsRow;
@property (nonatomic, strong) NSMenuItem *listenItem;
@property (nonatomic, strong) NSMenuItem *llmItem;
@property (nonatomic, strong) NSArray<NSMenuItem *> *asrItems;
@property (nonatomic, strong) NSArray<NSMenuItem *> *posItems;
@property (nonatomic, assign) FFMenuCallbacks cbs;
@end

static FFMenuController *g_menu = nil;

@implementation FFMenuController

- (instancetype)initWithCallbacks:(FFMenuCallbacks)cbs {
    self = [super init];
    if (!self) return nil;
    _cbs = cbs;

    _statusItem = [[NSStatusBar systemStatusBar] statusItemWithLength:NSVariableStatusItemLength];
    [self applyIconForState:0];

    NSMenu *menu = [[NSMenu alloc] initWithTitle:@"Cadent"];

    _statusRow = [[NSMenuItem alloc] initWithTitle:@"Cadent — Ready" action:nil keyEquivalent:@""];
    _statusRow.enabled = NO;
    [menu addItem:_statusRow];

    _statsRow = [[NSMenuItem alloc] initWithTitle:@"0 dictations" action:nil keyEquivalent:@""];
    _statsRow.enabled = NO;
    [menu addItem:_statsRow];

    [menu addItem:[NSMenuItem separatorItem]];

    _listenItem = [[NSMenuItem alloc] initWithTitle:@"Listening" action:@selector(onToggleListen:) keyEquivalent:@""];
    _listenItem.target = self;
    _listenItem.state = NSControlStateValueOn;
    [menu addItem:_listenItem];

    _llmItem = [[NSMenuItem alloc] initWithTitle:@"AI Reformatting" action:@selector(onToggleLlm:) keyEquivalent:@""];
    _llmItem.target = self;
    _llmItem.state = NSControlStateValueOn;
    [menu addItem:_llmItem];

    /* ASR engine submenu */
    NSMenuItem *asrParent = [[NSMenuItem alloc] initWithTitle:@"Speech Engine" action:nil keyEquivalent:@""];
    NSMenu *asrSub = [[NSMenu alloc] initWithTitle:@"Speech Engine"];
    NSMutableArray<NSMenuItem *> *asrArr = [NSMutableArray array];
    for (NSString *name in @[@"nemotron-ane", @"nemotron", @"parakeet", @"parakeet-eou", @"apple"]) {
        NSMenuItem *it = [[NSMenuItem alloc] initWithTitle:name action:@selector(onPickAsr:) keyEquivalent:@""];
        it.target = self;
        [asrSub addItem:it];
        [asrArr addObject:it];
    }
    asrParent.submenu = asrSub;
    _asrItems = asrArr;
    [menu addItem:asrParent];

    /* Pill position submenu */
    NSMenuItem *posParent = [[NSMenuItem alloc] initWithTitle:@"Pill Position" action:nil keyEquivalent:@""];
    NSMenu *posSub = [[NSMenu alloc] initWithTitle:@"Pill Position"];
    NSArray<NSString *> *posNames = @[@"Bottom", @"Left", @"Right"];
    NSMutableArray<NSMenuItem *> *posArr = [NSMutableArray array];
    for (NSInteger i = 0; i < (NSInteger)posNames.count; i++) {
        NSMenuItem *it = [[NSMenuItem alloc] initWithTitle:posNames[i] action:@selector(onPickPos:) keyEquivalent:@""];
        it.target = self;
        it.tag = i;
        [posSub addItem:it];
        [posArr addObject:it];
    }
    posParent.submenu = posSub;
    _posItems = posArr;
    [menu addItem:posParent];

    [menu addItem:[NSMenuItem separatorItem]];

    NSMenuItem *copyLast = [[NSMenuItem alloc] initWithTitle:@"Copy Last" action:@selector(onCopyLast:) keyEquivalent:@""];
    copyLast.target = self;
    [menu addItem:copyLast];

    NSMenuItem *editCfg = [[NSMenuItem alloc] initWithTitle:@"Edit config.toml…" action:@selector(onEditConfig:) keyEquivalent:@""];
    editCfg.target = self;
    [menu addItem:editCfg];

    NSMenuItem *reloadCfg = [[NSMenuItem alloc] initWithTitle:@"Reload Config" action:@selector(onReloadConfig:) keyEquivalent:@"r"];
    reloadCfg.target = self;
    [menu addItem:reloadCfg];

    [menu addItem:[NSMenuItem separatorItem]];

    NSMenuItem *quit = [[NSMenuItem alloc] initWithTitle:@"Quit Cadent" action:@selector(onQuit:) keyEquivalent:@"q"];
    quit.target = self;
    [menu addItem:quit];

    _statusItem.menu = menu;
    return self;
}

- (void)applyIconForState:(int32_t)state {
    NSString *sym = @"waveform";
    switch (state) {
        case 1: sym = @"waveform.circle.fill"; break;
        case 2: sym = @"record.circle.fill"; break;
        case 3: sym = @"ellipsis.circle"; break;
        case 4: sym = @"pause.circle"; break;
        case 5: sym = @"exclamationmark.triangle"; break;
        default: sym = @"waveform"; break;
    }
    NSImage *img = [NSImage imageWithSystemSymbolName:sym accessibilityDescription:@"Cadent"];
    if (img) {
        img.template = YES;
        self.statusItem.button.image = img;
        self.statusItem.button.title = @"";
    } else {
        self.statusItem.button.title = @"C";
    }
}

- (void)onToggleListen:(id)s { (void)s; if (self.cbs.on_toggle_listening) self.cbs.on_toggle_listening(); }
- (void)onToggleLlm:(id)s    { (void)s; if (self.cbs.on_toggle_llm) self.cbs.on_toggle_llm(); }
- (void)onPickAsr:(NSMenuItem *)it {
    if (self.cbs.on_pick_asr) self.cbs.on_pick_asr([it.title UTF8String]);
}
- (void)onPickPos:(NSMenuItem *)it {
    if (self.cbs.on_pick_position) self.cbs.on_pick_position((int32_t)it.tag);
}
- (void)onCopyLast:(id)s     { (void)s; if (self.cbs.on_copy_last) self.cbs.on_copy_last(); }
- (void)onEditConfig:(id)s   { (void)s; if (self.cbs.on_edit_config) self.cbs.on_edit_config(); }
- (void)onReloadConfig:(id)s { (void)s; if (self.cbs.on_reload_config) self.cbs.on_reload_config(); }
- (void)onQuit:(id)s         { (void)s; if (self.cbs.on_quit) self.cbs.on_quit(); }

@end

void ff_menubar_init(const FFMenuCallbacks *cbs) {
    FFMenuCallbacks copy = cbs ? *cbs : (FFMenuCallbacks){0};
    dispatch_async(dispatch_get_main_queue(), ^{
        g_menu = [[FFMenuController alloc] initWithCallbacks:copy];
    });
}

void ff_menubar_update(int32_t state,
                       const char *status_text,
                       int32_t listening,
                       int32_t llm_enabled,
                       const char *asr_name,
                       int32_t position,
                       const char *stats_line) {
    NSString *st = status_text ? [NSString stringWithUTF8String:status_text] : @"Ready";
    NSString *asr = asr_name ? [NSString stringWithUTF8String:asr_name] : @"";
    NSString *stats = stats_line ? [NSString stringWithUTF8String:stats_line] : @"";
    dispatch_async(dispatch_get_main_queue(), ^{
        if (!g_menu) return;
        [g_menu applyIconForState:state];
        g_menu.statusRow.title = st;
        if (stats.length > 0) g_menu.statsRow.title = stats;
        g_menu.listenItem.state = listening ? NSControlStateValueOn : NSControlStateValueOff;
        g_menu.llmItem.state = llm_enabled ? NSControlStateValueOn : NSControlStateValueOff;
        for (NSMenuItem *it in g_menu.asrItems) {
            it.state = [it.title isEqualToString:asr] ? NSControlStateValueOn : NSControlStateValueOff;
        }
        for (NSMenuItem *it in g_menu.posItems) {
            it.state = (it.tag == position) ? NSControlStateValueOn : NSControlStateValueOff;
        }
    });
}
