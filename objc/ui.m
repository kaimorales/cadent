/* Surface: Workbench (DESIGN.md)
 * Warm dark workstation chrome (#14120B surface, #1B1913 canvas, #EDECEC ink,
 * #F54E00 rare punctuation accent, 4px radius, 1px hairlines, flat chrome,
 * weight-400 system UI + 11pt mono readouts, 150ms 2px ease motion). */

#import <Cocoa/Cocoa.h>
#import <QuartzCore/QuartzCore.h>
#import <dispatch/dispatch.h>
#import <math.h>
#import <stdatomic.h>
#import <string.h>
#import <unistd.h>
#import "macos_bridge.h"

/* =========================================================================
 * Workbench color tokens (warm dark & warm paper light per DESIGN.md)
 * ========================================================================= */

static _Atomic int32_t g_theme_mode = 0; /* 0=system, 1=light, 2=dark */

int32_t ff_theme_is_dark(void) {
    int32_t mode = atomic_load_explicit(&g_theme_mode, memory_order_relaxed);
    if (mode == 1) return 0;
    if (mode == 2) return 1;
    NSAppearance *eff = [NSApp effectiveAppearance];
    if (!eff) return 1;
    NSAppearanceName best = [eff bestMatchFromAppearancesWithNames:@[
        NSAppearanceNameDarkAqua,
        NSAppearanceNameAqua,
    ]];
    return [best isEqualToString:NSAppearanceNameDarkAqua] ? 1 : 0;
}

static void ff_overlay_refresh_theme(void);

void ff_theme_set(int32_t theme_code) {
    if (theme_code < 0 || theme_code > 2) theme_code = 0;
    atomic_store_explicit(&g_theme_mode, theme_code, memory_order_relaxed);
    void (^apply)(void) = ^{
        NSApplication *app = [NSApplication sharedApplication];
        if (theme_code == 1) {
            [app setAppearance:[NSAppearance appearanceNamed:NSAppearanceNameAqua]];
        } else if (theme_code == 2) {
            [app setAppearance:[NSAppearance appearanceNamed:NSAppearanceNameDarkAqua]];
        } else {
            [app setAppearance:nil];
        }
        ff_overlay_refresh_theme();
        ff_dashboard_theme_changed();
    };
    if ([NSThread isMainThread]) {
        apply();
    } else {
        dispatch_async(dispatch_get_main_queue(), apply);
    }
}

static inline NSColor *wb_rgb(int r, int g, int b, CGFloat a) {
    return [NSColor colorWithSRGBRed:(r / 255.0) green:(g / 255.0) blue:(b / 255.0) alpha:a];
}

static inline NSColor *wb_surface(void) {
    return ff_theme_is_dark() ? wb_rgb(0x14, 0x12, 0x0B, 0.98) : wb_rgb(0xF7, 0xF7, 0xF4, 0.98);
}
static inline NSColor *wb_canvas(void) {
    return ff_theme_is_dark() ? wb_rgb(0x1B, 0x19, 0x13, 1.00) : wb_rgb(0xE6, 0xE5, 0xE0, 1.00);
}
static inline NSColor *wb_track(void) {
    return ff_theme_is_dark() ? wb_rgb(0x2A, 0x26, 0x1D, 1.00) : wb_rgb(0xDC, 0xD9, 0xD1, 1.00);
}
static inline NSColor *wb_ink(CGFloat a) {
    return ff_theme_is_dark() ? wb_rgb(0xED, 0xEC, 0xEC, a) : wb_rgb(0x26, 0x25, 0x1E, a);
}
static inline NSColor *wb_accent(CGFloat a)   { return wb_rgb(0xF5, 0x4E, 0x00, a); }
static inline NSColor *wb_danger(CGFloat a) {
    return ff_theme_is_dark() ? wb_rgb(0xC9, 0x4A, 0x38, a) : wb_rgb(0xC0, 0x39, 0x2B, a);
}

/* =========================================================================
 * App lifecycle + standard Edit/Window shortcuts + Dock reopen -> Dashboard
 * ========================================================================= */

@interface FFAppDelegate : NSObject <NSApplicationDelegate>
@end

@implementation FFAppDelegate
- (BOOL)applicationShouldHandleReopen:(NSApplication *)sender hasVisibleWindows:(BOOL)flag {
    (void)sender;
    (void)flag;
    ff_dashboard_show(0);
    return YES;
}
- (void)ffQuitCleanly:(id)sender {
    (void)sender;
    _exit(0);
}
@end

static FFAppDelegate *g_app_delegate = nil;

static void install_standard_main_menu(NSApplication *app, id delegate) {
    NSMenu *mainMenu = [[NSMenu alloc] initWithTitle:@""];

    NSMenuItem *appItem = [[NSMenuItem alloc] initWithTitle:@"Cadent" action:nil keyEquivalent:@""];
    NSMenu *appMenu = [[NSMenu alloc] initWithTitle:@"Cadent"];
    NSMenuItem *quitItem = [[NSMenuItem alloc] initWithTitle:@"Quit Cadent" action:@selector(ffQuitCleanly:) keyEquivalent:@"q"];
    quitItem.target = delegate;
    [appMenu addItem:quitItem];
    appItem.submenu = appMenu;
    [mainMenu addItem:appItem];

    NSMenuItem *editItem = [[NSMenuItem alloc] initWithTitle:@"Edit" action:nil keyEquivalent:@""];
    NSMenu *editMenu = [[NSMenu alloc] initWithTitle:@"Edit"];
    [editMenu addItemWithTitle:@"Undo" action:@selector(undo:) keyEquivalent:@"z"];
    [editMenu addItemWithTitle:@"Redo" action:@selector(redo:) keyEquivalent:@"Z"];
    [editMenu addItem:[NSMenuItem separatorItem]];
    [editMenu addItemWithTitle:@"Cut" action:@selector(cut:) keyEquivalent:@"x"];
    [editMenu addItemWithTitle:@"Copy" action:@selector(copy:) keyEquivalent:@"c"];
    [editMenu addItemWithTitle:@"Paste" action:@selector(paste:) keyEquivalent:@"v"];
    [editMenu addItemWithTitle:@"Select All" action:@selector(selectAll:) keyEquivalent:@"a"];
    editItem.submenu = editMenu;
    [mainMenu addItem:editItem];

    NSMenuItem *winItem = [[NSMenuItem alloc] initWithTitle:@"Window" action:nil keyEquivalent:@""];
    NSMenu *winMenu = [[NSMenu alloc] initWithTitle:@"Window"];
    [winMenu addItemWithTitle:@"Close" action:@selector(performClose:) keyEquivalent:@"w"];
    winItem.submenu = winMenu;
    [mainMenu addItem:winItem];

    app.mainMenu = mainMenu;
}

void ff_app_init(void) {
    @autoreleasepool {
        NSApplication *app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyAccessory];
        g_app_delegate = [[FFAppDelegate alloc] init];
        app.delegate = g_app_delegate;
        install_standard_main_menu(app, g_app_delegate);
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
 * Lock-free RMS level ring for HUD waveform (written on audio RT thread)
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
 * Workbench Floating HUD (NSPanel, non-activating, flat 4px hairline chrome)
 * ========================================================================= */

typedef enum {
    FFModeHidden = 0,
    FFModeRecording = 1,
    FFModeLatched = 2,
    FFModeWorking = 3,
    FFModeToast = 4,
    FFModeCard = 5,
} FFPillMode;

static const CGFloat WORK_RADIUS = 12.0;
static const CGFloat COMPACT_W = 148.0, COMPACT_H = 28.0;
static const CGFloat PREVIEW_W = 360.0, PREVIEW_EXTRA_H = 26.0;
static const CGFloat LATCHED_W = 186.0, LATCHED_H = 28.0;
static const CGFloat WORKING_W = 148.0, WORKING_H = 28.0;
static const CGFloat LATCHED_BTN = 20.0;
static const CGFloat TOAST_W = 288.0, TOAST_H = 52.0;
static const CGFloat CARD_W = 368.0;
static const CGFloat BOTTOM_MARGIN = 64.0, SIDE_MARGIN = 14.0;
static const CGFloat BAR_W = 2.0, BAR_GAP = 2.0;

static void (*g_on_stop)(void) = NULL;
static void (*g_on_cancel)(void) = NULL;
static void (*g_on_copy)(const char *) = NULL;

@interface FFPillView : NSView
@property (nonatomic, assign) FFPillMode mode;
@property (nonatomic, assign) BOOL vertical;
@property (nonatomic, assign) double phase;
@property (nonatomic, assign) CFTimeInterval stateStartedAt;
@property (nonatomic, copy) NSString *toastTitle;
@property (nonatomic, copy) NSString *toastSub;
@property (nonatomic, copy) NSString *cardText;
@property (nonatomic, copy) NSString *partialText;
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

- (NSString *)elapsedMonoString {
    double secs = self.stateStartedAt > 0.0 ? (CACurrentMediaTime() - self.stateStartedAt) : 0.0;
    if (secs < 0.0) secs = 0.0;
    int total = (int)secs;
    if (total < 60) {
        return [NSString stringWithFormat:@"%02d:%02d", 0, total];
    }
    return [NSString stringWithFormat:@"%02d:%02d", total / 60, total % 60];
}

- (void)drawWaveformInRect:(NSRect)r maxH:(CGFloat)maxH {
    int count = (int)((r.size.width - 4.0) / (BAR_W + BAR_GAP));
    if (count < 4) count = 4;
    if (count > 20) count = 20;
    if (count > LEVEL_SLOTS) count = LEVEL_SLOTS;
    float levels[LEVEL_SLOTS];
    snapshot_levels(levels, count);

    CGFloat totalW = count * BAR_W + (count - 1) * BAR_GAP;
    CGFloat x = r.origin.x + (r.size.width - totalW) * 0.5;
    CGFloat midY = r.origin.y + r.size.height * 0.5;

    for (int i = 0; i < count; i++) {
        double floorWave = 0.12 + 0.05 * sin(self.phase * 1.2 - (double)i * 0.38);
        double amp = fmax((double)levels[i], floorWave);
        CGFloat h = (CGFloat)fmin(fmax(2.0, amp * maxH * 2.0), maxH * 2.0);
        CGFloat alpha = (levels[i] > 0.05f) ? 0.92 : 0.45;
        [wb_ink(alpha) set];
        NSBezierPath *bar = [NSBezierPath bezierPathWithRoundedRect:NSMakeRect(x, midY - h * 0.5, BAR_W, h)
                                                            xRadius:1.0 yRadius:1.0];
        [bar fill];
        x += BAR_W + BAR_GAP;
    }
}

/* Workbench 4px square control button (neutral fill for confirm, subtle hairline for cancel) */
- (void)drawActionButton:(NSRect)r isConfirm:(BOOL)isConfirm hot:(BOOL)hot pressed:(BOOL)pressed {
    if (isConfirm) {
        CGFloat a = pressed ? 0.78 : (hot ? 1.00 : 0.92);
        [wb_ink(a) set];
        [[NSBezierPath bezierPathWithRoundedRect:r xRadius:6.0 yRadius:6.0] fill];
    } else {
        if (pressed) {
            [wb_danger(0.24) set];
            [[NSBezierPath bezierPathWithRoundedRect:r xRadius:6.0 yRadius:6.0] fill];
        } else if (hot) {
            [wb_danger(0.16) set];
            [[NSBezierPath bezierPathWithRoundedRect:r xRadius:6.0 yRadius:6.0] fill];
        } else {
            [wb_canvas() set];
            [[NSBezierPath bezierPathWithRoundedRect:r xRadius:6.0 yRadius:6.0] fill];
        }
        NSBezierPath *bdr = [NSBezierPath bezierPathWithRoundedRect:NSInsetRect(r, 0.5, 0.5) xRadius:5.5 yRadius:5.5];
        bdr.lineWidth = 1.0;
        [(hot ? wb_danger(0.55) : wb_ink(0.14)) set];
        [bdr stroke];
    }

    CGFloat cx = NSMidX(r), cy = NSMidY(r), arm = 3.6;
    if (self.vertical) {
        [NSGraphicsContext saveGraphicsState];
        NSAffineTransform *t = [NSAffineTransform transform];
        [t translateXBy:cx yBy:cy];
        [t rotateByDegrees:90.0];
        [t translateXBy:-cx yBy:-cy];
        [t concat];
    }
    NSBezierPath *p = [NSBezierPath bezierPath];
    if (!isConfirm) {
        [p moveToPoint:NSMakePoint(cx - arm, cy - arm)];
        [p lineToPoint:NSMakePoint(cx + arm, cy + arm)];
        [p moveToPoint:NSMakePoint(cx - arm, cy + arm)];
        [p lineToPoint:NSMakePoint(cx + arm, cy - arm)];
        [(hot ? wb_danger(0.95) : wb_ink(0.75)) set];
    } else {
        [p moveToPoint:NSMakePoint(cx - arm, cy + 0.3)];
        [p lineToPoint:NSMakePoint(cx - 0.8, cy - arm + 0.8)];
        [p lineToPoint:NSMakePoint(cx + arm + 0.4, cy + arm - 0.4)];
        [wb_surface() set];
    }
    p.lineWidth = 1.4;
    p.lineCapStyle = NSLineCapStyleRound;
    p.lineJoinStyle = NSLineJoinStyleRound;
    [p stroke];
    if (self.vertical) [NSGraphicsContext restoreGraphicsState];
}

- (void)drawBodyInRect:(NSRect)b {
    NSFont *monoSmall = [NSFont monospacedDigitSystemFontOfSize:11.5 weight:NSFontWeightRegular];
    NSFont *uiRegular = [NSFont systemFontOfSize:13.0 weight:NSFontWeightRegular];

    if (self.mode == FFModeRecording) {
        BOOL hasPreview = (!self.vertical && self.partialText.length > 0 && b.size.height > COMPACT_H + 8.0);
        NSRect bar = hasPreview ? NSMakeRect(0, 0, b.size.width, COMPACT_H) : b;
        if (hasPreview) {
            /* Quiet 1-line live partial transcript above the waveform bar (left-truncated so newest words stay visible) */
            NSFont *pFont = [NSFont systemFontOfSize:12.0 weight:NSFontWeightRegular];
            NSMutableParagraphStyle *ps = [[NSMutableParagraphStyle alloc] init];
            ps.lineBreakMode = NSLineBreakByTruncatingHead;
            NSDictionary *pAttrs = @{
                NSFontAttributeName: pFont,
                NSForegroundColorAttributeName: wb_ink(0.86),
                NSParagraphStyleAttributeName: ps,
            };
            CGFloat lineH = ceil(pFont.ascender - pFont.descender);
            CGFloat py = COMPACT_H + floor((PREVIEW_EXTRA_H - lineH) * 0.5);
            NSRect topRect = NSMakeRect(10.0, py, b.size.width - 20.0, lineH);
            [self.partialText drawWithRect:topRect
                                   options:NSStringDrawingUsesLineFragmentOrigin | NSStringDrawingTruncatesLastVisibleLine
                                attributes:pAttrs];
            [wb_ink(0.08) set];
            [[NSBezierPath bezierPathWithRect:NSMakeRect(1.0, COMPACT_H, b.size.width - 2.0, 1.0)] fill];
        }

        /* Rare Workbench orange punctuation dot on the left */
        CGFloat dotD = 5.0;
        CGFloat dotY = bar.origin.y + (bar.size.height - dotD) * 0.5;
        [wb_accent(1.0) set];
        [[NSBezierPath bezierPathWithOvalInRect:NSMakeRect(10.0, dotY, dotD, dotD)] fill];

        /* Right mono elapsed counter */
        NSString *elapsed = [self elapsedMonoString];
        NSDictionary *mAttrs = @{
            NSFontAttributeName: monoSmall,
            NSForegroundColorAttributeName: wb_ink(0.60),
        };
        NSSize esz = [elapsed sizeWithAttributes:mAttrs];
        CGFloat timeX = bar.size.width - esz.width - 10.0;
        if (!self.vertical) {
            [elapsed drawAtPoint:NSMakePoint(timeX, bar.origin.y + (bar.size.height - esz.height) * 0.5) withAttributes:mAttrs];
            CGFloat waveX = 21.0;
            CGFloat waveW = fmax(24.0, timeX - waveX - 8.0);
            [self drawWaveformInRect:NSMakeRect(waveX, bar.origin.y, waveW, bar.size.height) maxH:bar.size.height * 0.34];
        } else {
            [self drawWaveformInRect:NSMakeRect(20.0, 0, bar.size.width - 28.0, bar.size.height) maxH:bar.size.height * 0.34];
        }
    } else if (self.mode == FFModeLatched) {
        BOOL hasPreview = (!self.vertical && self.partialText.length > 0 && b.size.height > LATCHED_H + 8.0);
        NSRect bar = hasPreview ? NSMakeRect(0, 0, b.size.width, LATCHED_H) : b;
        if (hasPreview) {
            NSFont *pFont = [NSFont systemFontOfSize:12.0 weight:NSFontWeightRegular];
            NSMutableParagraphStyle *ps = [[NSMutableParagraphStyle alloc] init];
            ps.lineBreakMode = NSLineBreakByTruncatingHead;
            NSDictionary *pAttrs = @{
                NSFontAttributeName: pFont,
                NSForegroundColorAttributeName: wb_ink(0.86),
                NSParagraphStyleAttributeName: ps,
            };
            CGFloat lineH = ceil(pFont.ascender - pFont.descender);
            CGFloat py = LATCHED_H + floor((PREVIEW_EXTRA_H - lineH) * 0.5);
            NSRect topRect = NSMakeRect(10.0, py, b.size.width - 20.0, lineH);
            [self.partialText drawWithRect:topRect
                                   options:NSStringDrawingUsesLineFragmentOrigin | NSStringDrawingTruncatesLastVisibleLine
                                attributes:pAttrs];
            [wb_ink(0.08) set];
            [[NSBezierPath bezierPathWithRect:NSMakeRect(1.0, LATCHED_H, b.size.width - 2.0, 1.0)] fill];
        }

        CGFloat inset = (bar.size.height - LATCHED_BTN) * 0.5;
        self.cancelRect = NSMakeRect(inset + 2.0, bar.origin.y + inset, LATCHED_BTN, LATCHED_BTN);
        self.stopRect = NSMakeRect(bar.size.width - inset - LATCHED_BTN - 2.0, bar.origin.y + inset, LATCHED_BTN, LATCHED_BTN);
        [self drawActionButton:self.cancelRect isConfirm:NO hot:(self.hotTarget == 1) pressed:(self.pressedTarget == 1)];
        [self drawActionButton:self.stopRect isConfirm:YES hot:(self.hotTarget == 2) pressed:(self.pressedTarget == 2)];

        /* Live orange dot next to cancel button */
        CGFloat dotX = NSMaxX(self.cancelRect) + 8.0;
        CGFloat dotD = 5.0;
        [wb_accent(1.0) set];
        [[NSBezierPath bezierPathWithOvalInRect:NSMakeRect(dotX, bar.origin.y + (bar.size.height - dotD) * 0.5, dotD, dotD)] fill];

        NSString *elapsed = [self elapsedMonoString];
        NSDictionary *mAttrs = @{
            NSFontAttributeName: monoSmall,
            NSForegroundColorAttributeName: wb_ink(0.60),
        };
        NSSize esz = [elapsed sizeWithAttributes:mAttrs];
        if (!self.vertical) {
            CGFloat timeX = NSMinX(self.stopRect) - esz.width - 8.0;
            [elapsed drawAtPoint:NSMakePoint(timeX, bar.origin.y + (bar.size.height - esz.height) * 0.5) withAttributes:mAttrs];
            CGFloat waveX = dotX + dotD + 7.0;
            CGFloat waveW = fmax(20.0, timeX - waveX - 6.0);
            [self drawWaveformInRect:NSMakeRect(waveX, bar.origin.y, waveW, bar.size.height) maxH:bar.size.height * 0.32];
        } else {
            CGFloat waveX = dotX + dotD + 6.0;
            CGFloat waveW = fmax(20.0, NSMinX(self.stopRect) - waveX - 6.0);
            [self drawWaveformInRect:NSMakeRect(waveX, 0, waveW, bar.size.height) maxH:bar.size.height * 0.32];
        }
    } else if (self.mode == FFModeWorking) {
        /* Per DESIGN.md Rule 7 & Anti-patterns: NO three-dot spinner.
         * Show real state label + elapsed timer + directional 1.5px linear sweep rail. */
        double secs = self.stateStartedAt > 0.0 ? (CACurrentMediaTime() - self.stateStartedAt) : 0.0;
        if (secs < 0.0) secs = 0.0;
        NSString *lbl = @"Transcribing";
        NSString *dur = [NSString stringWithFormat:@"%.1fs", secs];
        NSDictionary *lAttrs = @{
            NSFontAttributeName: monoSmall,
            NSForegroundColorAttributeName: wb_ink(0.92),
        };
        NSDictionary *dAttrs = @{
            NSFontAttributeName: monoSmall,
            NSForegroundColorAttributeName: wb_ink(0.55),
        };
        NSSize lsz = [lbl sizeWithAttributes:lAttrs];
        NSSize dsz = [dur sizeWithAttributes:dAttrs];
        if (!self.vertical) {
            [lbl drawAtPoint:NSMakePoint(10.0, (b.size.height - lsz.height) * 0.5 + 1.0) withAttributes:lAttrs];
            [dur drawAtPoint:NSMakePoint(b.size.width - dsz.width - 10.0, (b.size.height - dsz.height) * 0.5 + 1.0) withAttributes:dAttrs];
        }
        /* Directional bottom track + accent sweep bar */
        CGFloat trackX = 14.0, trackW = b.size.width - 28.0, trackY = 3.0, trackH = 1.5;
        [wb_track() set];
        [[NSBezierPath bezierPathWithRect:NSMakeRect(trackX, trackY, trackW, trackH)] fill];
        double u = fmod(self.phase * 0.12, 1.0);
        CGFloat segW = trackW * 0.34;
        CGFloat segX = trackX + (CGFloat)(u * (trackW + segW)) - segW;
        CGFloat clipL = fmax(trackX, segX);
        CGFloat clipR = fmin(trackX + trackW, segX + segW);
        if (clipR > clipL) {
            [wb_accent(0.95) set];
            [[NSBezierPath bezierPathWithRect:NSMakeRect(clipL, trackY, clipR - clipL, trackH)] fill];
        }
    } else if (self.mode == FFModeToast) {
        /* Weight 400 sentence-case title + 11pt mono muted detail */
        NSDictionary *tAttrs = @{
            NSFontAttributeName: uiRegular,
            NSForegroundColorAttributeName: wb_ink(0.96),
        };
        NSDictionary *sAttrs = @{
            NSFontAttributeName: monoSmall,
            NSForegroundColorAttributeName: wb_ink(0.60),
        };
        if (self.toastSub.length > 0) {
            [self.toastTitle drawAtPoint:NSMakePoint(14.0, b.size.height - 23.0) withAttributes:tAttrs];
            [self.toastSub drawAtPoint:NSMakePoint(14.0, 9.0) withAttributes:sAttrs];
        } else {
            NSSize tsz = [self.toastTitle sizeWithAttributes:tAttrs];
            [self.toastTitle drawAtPoint:NSMakePoint(14.0, (b.size.height - tsz.height) * 0.5) withAttributes:tAttrs];
        }
    } else if (self.mode == FFModeCard) {
        CGFloat w = b.size.width, h = b.size.height;

        /* Top mono header + quiet 4px close button */
        NSDictionary *hintAttrs = @{
            NSFontAttributeName: monoSmall,
            NSForegroundColorAttributeName: wb_ink(0.55),
        };
        [@"No text field focused" drawAtPoint:NSMakePoint(14.0, h - 25.0) withAttributes:hintAttrs];

        self.closeRect = NSMakeRect(w - 32.0, h - 30.0, 20.0, 20.0);
        [self drawActionButton:self.closeRect isConfirm:NO hot:(self.hotTarget == 4) pressed:(self.pressedTarget == 4)];

        /* 1px header divider hairline */
        [wb_ink(0.09) set];
        [[NSBezierPath bezierPathWithRect:NSMakeRect(1.0, h - 36.0, w - 2.0, 1.0)] fill];

        NSMutableParagraphStyle *ps = [[NSMutableParagraphStyle alloc] init];
        ps.lineBreakMode = NSLineBreakByWordWrapping;
        ps.lineSpacing = 3.0;
        NSDictionary *bodyAttrs = @{
            NSFontAttributeName: uiRegular,
            NSForegroundColorAttributeName: wb_ink(0.94),
            NSParagraphStyleAttributeName: ps,
        };
        [self.cardText drawInRect:NSMakeRect(14.0, 46.0, w - 28.0, h - 92.0) withAttributes:bodyAttrs];

        /* Workbench primary action: warm-neutral #EDECEC button with #14120B label, 4px radius */
        self.copyRect = NSMakeRect(w - 76.0, 10.0, 62.0, 26.0);
        CGFloat btnA = (self.pressedTarget == 3) ? 0.78 : (self.hotTarget == 3 ? 1.00 : 0.92);
        [wb_ink(btnA) set];
        [[NSBezierPath bezierPathWithRoundedRect:self.copyRect xRadius:7.0 yRadius:7.0] fill];
        NSDictionary *btnAttrs = @{
            NSFontAttributeName: [NSFont systemFontOfSize:12.0 weight:NSFontWeightRegular],
            NSForegroundColorAttributeName: wb_surface(),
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
    CGFloat minDim = fmin(b.size.width, b.size.height);
    CGFloat rad = (minDim <= 32.0) ? (minDim * 0.5) : WORK_RADIUS;
    [wb_surface() set];
    [[NSBezierPath bezierPathWithRoundedRect:b xRadius:rad yRadius:rad] fill];

    NSBezierPath *edge = [NSBezierPath bezierPathWithRoundedRect:NSInsetRect(b, 0.5, 0.5)
                                                         xRadius:rad - 0.5
                                                         yRadius:rad - 0.5];
    edge.lineWidth = 1.0;
    [wb_ink(0.12) set];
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

static void ff_overlay_refresh_theme(void) {
    if (!g_overlay || !g_overlay.panel) return;
    g_overlay.panel.appearance = [NSApp appearance];
    [g_overlay.view setNeedsDisplay:YES];
}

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
    /* Per DESIGN.md: App chrome stays flat — depth from warm fill + 1px hairline */
    p.hasShadow = NO;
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
    CAMediaTimingFunction *ease = [CAMediaTimingFunction functionWithControlPoints:0.4f :0.0f :0.2f :1.0f];
    if (self.panel.isVisible) {
        [NSAnimationContext runAnimationGroup:^(NSAnimationContext *ctx) {
            ctx.duration = 0.14;
            ctx.timingFunction = ease;
            self.panel.animator.alphaValue = 1.0;
            [self.panel.animator setFrame:target display:YES];
        }];
        return;
    }
    /* Per DESIGN.md Workbench motion: 150ms fade + 2px subtle rise, zero spring */
    CGFloat dx = (self.position == 1) ? -2.0 : (self.position == 2 ? 2.0 : 0.0);
    CGFloat dy = (dx == 0.0) ? -2.0 : 0.0;
    NSRect start = NSMakeRect(target.origin.x + dx, target.origin.y + dy, sz.width, sz.height);
    [self.panel setFrame:start display:NO];
    self.panel.alphaValue = 0.0;
    [self.panel orderFrontRegardless];
    [NSAnimationContext runAnimationGroup:^(NSAnimationContext *ctx) {
        ctx.duration = 0.15;
        ctx.timingFunction = ease;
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
    CAMediaTimingFunction *ease = [CAMediaTimingFunction functionWithControlPoints:0.4f :0.0f :0.2f :1.0f];
    [NSAnimationContext runAnimationGroup:^(NSAnimationContext *ctx) {
        ctx.duration = 0.12;
        ctx.timingFunction = ease;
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
    });
}

void ff_overlay_set_partial(const char *utf8_or_null) {
    NSString *txt = (utf8_or_null && utf8_or_null[0]) ? [NSString stringWithUTF8String:utf8_or_null] : @"";
    dispatch_async(dispatch_get_main_queue(), ^{
        if (!g_overlay) return;
        if (g_overlay.view.mode != FFModeRecording && g_overlay.view.mode != FFModeLatched) return;
        if ([g_overlay.view.partialText isEqualToString:txt]) return;
        BOOL had = (g_overlay.view.partialText.length > 0);
        BOOL has = (txt.length > 0);
        g_overlay.view.partialText = txt;
        if (!g_overlay.view.vertical && had != has) {
            CGFloat baseW = (g_overlay.view.mode == FFModeLatched) ? LATCHED_W : COMPACT_W;
            CGFloat baseH = (g_overlay.view.mode == FFModeLatched) ? LATCHED_H : COMPACT_H;
            NSSize sz = has ? NSMakeSize(PREVIEW_W, baseH + PREVIEW_EXTRA_H) : NSMakeSize(baseW, baseH);
            [g_overlay appearWithSize:sz];
        }
        [g_overlay.view setNeedsDisplay:YES];
    });
}

void ff_overlay_show_recording(void) {
    reset_levels();
    dispatch_async(dispatch_get_main_queue(), ^{
        if (!g_overlay) g_overlay = [[FFOverlayController alloc] init];
        NSSize sz = [g_overlay sizeForWidth:COMPACT_W height:COMPACT_H allowVertical:YES];
        g_overlay.panel.ignoresMouseEvents = YES;
        g_overlay.view.vertical = (sz.width < sz.height);
        g_overlay.view.partialText = @"";
        g_overlay.view.mode = FFModeRecording;
        g_overlay.view.stateStartedAt = CACurrentMediaTime();
        [g_overlay appearWithSize:sz];
        [g_overlay startAnimTimer];
    });
}

void ff_overlay_show_latched(void) {
    dispatch_async(dispatch_get_main_queue(), ^{
        if (!g_overlay) g_overlay = [[FFOverlayController alloc] init];
        BOOL hasPreview = (g_overlay.position == 0 && g_overlay.view.partialText.length > 0);
        NSSize sz = hasPreview
            ? NSMakeSize(PREVIEW_W, LATCHED_H + PREVIEW_EXTRA_H)
            : [g_overlay sizeForWidth:LATCHED_W height:LATCHED_H allowVertical:YES];
        g_overlay.panel.ignoresMouseEvents = NO;
        g_overlay.view.vertical = (g_overlay.position == 1 || g_overlay.position == 2);
        if (g_overlay.view.mode != FFModeRecording && g_overlay.view.mode != FFModeLatched) {
            g_overlay.view.stateStartedAt = CACurrentMediaTime();
        }
        g_overlay.view.mode = FFModeLatched;
        [g_overlay appearWithSize:sz];
        [g_overlay startAnimTimer];
    });
}

void ff_overlay_show_working(void) {
    dispatch_async(dispatch_get_main_queue(), ^{
        if (!g_overlay) g_overlay = [[FFOverlayController alloc] init];
        NSSize sz = [g_overlay sizeForWidth:WORKING_W height:WORKING_H allowVertical:YES];
        g_overlay.panel.ignoresMouseEvents = YES;
        g_overlay.view.vertical = (sz.width < sz.height);
        g_overlay.view.partialText = @"";
        g_overlay.view.mode = FFModeWorking;
        g_overlay.view.stateStartedAt = CACurrentMediaTime();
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
        ps.lineSpacing = 3.0;
        NSRect bound = [t boundingRectWithSize:NSMakeSize(CARD_W - 28.0, 1000.0)
                                       options:NSStringDrawingUsesLineFragmentOrigin
                                    attributes:@{NSFontAttributeName: [NSFont systemFontOfSize:13.0 weight:NSFontWeightRegular],
                                                 NSParagraphStyleAttributeName: ps}];
        CGFloat textH = fmin(fmax(bound.size.height, 22.0), 104.0);
        CGFloat cardH = round(48.0 + textH + 46.0);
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
 * Menu Bar (NSStatusItem + SF Symbols, sentence-case Workbench chrome)
 * ========================================================================= */

@interface FFMenuController : NSObject
@property (nonatomic, strong) NSStatusItem *statusItem;
@property (nonatomic, strong) NSMenuItem *statusRow;
@property (nonatomic, strong) NSMenuItem *statsRow;
@property (nonatomic, strong) NSMenuItem *axItem;
@property (nonatomic, strong) NSMenuItem *listenItem;
@property (nonatomic, strong) NSMenuItem *llmItem;
@property (nonatomic, strong) NSMenuItem *modeParent;
@property (nonatomic, strong) NSArray<NSMenuItem *> *modeItems;
@property (nonatomic, strong) NSMenuItem *triggerParent;
@property (nonatomic, strong) NSArray<NSMenuItem *> *triggerItems;
@property (nonatomic, strong) NSMenuItem *customTriggerItem;
@property (nonatomic, strong) NSMenu *modelsSub;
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

    _statsRow = [[NSMenuItem alloc] initWithTitle:@"0 dictations" action:@selector(onOpenDashboard:) keyEquivalent:@""];
    _statsRow.target = self;
    _statsRow.tag = 0;
    [menu addItem:_statsRow];

    NSMenuItem *openApp = [[NSMenuItem alloc] initWithTitle:@"Open Cadent…" action:@selector(onOpenDashboard:) keyEquivalent:@"o"];
    openApp.target = self;
    openApp.tag = 0;
    [menu addItem:openApp];

    NSMenuItem *openHist = [[NSMenuItem alloc] initWithTitle:@"Dictation history…" action:@selector(onOpenDashboard:) keyEquivalent:@"h"];
    openHist.target = self;
    openHist.tag = 1;
    [menu addItem:openHist];

    _axItem = [[NSMenuItem alloc] initWithTitle:@"Grant Accessibility permission…" action:@selector(onOpenAccessibility:) keyEquivalent:@""];
    _axItem.target = self;
    _axItem.hidden = YES;
    [menu addItem:_axItem];

    [menu addItem:[NSMenuItem separatorItem]];

    _listenItem = [[NSMenuItem alloc] initWithTitle:@"Listening" action:@selector(onToggleListen:) keyEquivalent:@""];
    _listenItem.target = self;
    _listenItem.state = NSControlStateValueOn;
    [menu addItem:_listenItem];

    _llmItem = [[NSMenuItem alloc] initWithTitle:@"AI reformatting" action:@selector(onToggleLlm:) keyEquivalent:@""];
    _llmItem.target = self;
    _llmItem.state = NSControlStateValueOn;
    [menu addItem:_llmItem];

    [menu addItem:[NSMenuItem separatorItem]];

    /* Dictation mode submenu: Push to talk vs Toggle (mute / unmute) */
    _modeParent = [[NSMenuItem alloc] initWithTitle:@"Dictation mode: Push to talk" action:nil keyEquivalent:@""];
    NSMenu *modeSub = [[NSMenu alloc] initWithTitle:@"Dictation mode"];
    NSArray<NSString *> *modeLabels = @[
        @"Push to talk (hold key)",
        @"Toggle (press to start / stop)",
    ];
    NSMutableArray<NSMenuItem *> *modeArr = [NSMutableArray array];
    for (NSInteger i = 0; i < (NSInteger)modeLabels.count; i++) {
        NSMenuItem *it = [[NSMenuItem alloc] initWithTitle:modeLabels[i] action:@selector(onPickMode:) keyEquivalent:@""];
        it.target = self;
        it.tag = i;
        [modeSub addItem:it];
        [modeArr addObject:it];
    }
    _modeParent.submenu = modeSub;
    _modeItems = modeArr;
    [menu addItem:_modeParent];

    /* Trigger key submenu: common presets + live Record custom key */
    _triggerParent = [[NSMenuItem alloc] initWithTitle:@"Trigger key: Fn" action:nil keyEquivalent:@""];
    NSMenu *trigSub = [[NSMenu alloc] initWithTitle:@"Trigger key"];
    NSArray<NSArray<NSString *> *> *presets = @[
        @[@"opt+space",  @"Option + Space"],
        @[@"ctrl+space", @"Control + Space"],
        @[@"fn",         @"Fn"],
        @[@"ralt",       @"Right Option"],
        @[@"lalt",       @"Left Option"],
        @[@"rcmd",       @"Right Command"],
        @[@"lcmd",       @"Left Command"],
        @[@"rctrl",      @"Right Control"],
        @[@"lctrl",      @"Left Control"],
        @[@"rshift",     @"Right Shift"],
        @[@"lshift",     @"Left Shift"],
        @[@"caps",       @"Caps Lock"],
        @[@"f18",        @"F18"],
        @[@"f19",        @"F19"],
    ];
    NSMutableArray<NSMenuItem *> *trigArr = [NSMutableArray array];
    for (NSArray<NSString *> *pair in presets) {
        NSMenuItem *it = [[NSMenuItem alloc] initWithTitle:pair[1] action:@selector(onPickTrigger:) keyEquivalent:@""];
        it.target = self;
        it.representedObject = pair[0];
        [trigSub addItem:it];
        [trigArr addObject:it];
    }
    _customTriggerItem = [[NSMenuItem alloc] initWithTitle:@"Custom" action:nil keyEquivalent:@""];
    _customTriggerItem.enabled = NO;
    _customTriggerItem.hidden = YES;
    [trigSub addItem:_customTriggerItem];
    [trigSub addItem:[NSMenuItem separatorItem]];
    NSMenuItem *recItem = [[NSMenuItem alloc] initWithTitle:@"Record custom key…" action:@selector(onRecordTrigger:) keyEquivalent:@""];
    recItem.target = self;
    [trigSub addItem:recItem];
    _triggerParent.submenu = trigSub;
    _triggerItems = trigArr;
    [menu addItem:_triggerParent];

    /* Models submenu: auto-discovered .gguf switcher + 1-click curated downloads */
    NSMenuItem *modelsParent = [[NSMenuItem alloc] initWithTitle:@"Models" action:nil keyEquivalent:@""];
    _modelsSub = [[NSMenu alloc] initWithTitle:@"Models"];
    modelsParent.submenu = _modelsSub;
    [menu addItem:modelsParent];
    [self rebuildModelsMenu:@[] activeLlm:@"" installedMask:0 downloadingText:@""];

    /* ASR engine submenu */
    NSMenuItem *asrParent = [[NSMenuItem alloc] initWithTitle:@"Speech engine" action:nil keyEquivalent:@""];
    NSMenu *asrSub = [[NSMenu alloc] initWithTitle:@"Speech engine"];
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

    /* HUD position submenu */
    NSMenuItem *posParent = [[NSMenuItem alloc] initWithTitle:@"HUD position" action:nil keyEquivalent:@""];
    NSMenu *posSub = [[NSMenu alloc] initWithTitle:@"HUD position"];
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

    NSMenuItem *copyLast = [[NSMenuItem alloc] initWithTitle:@"Copy last" action:@selector(onCopyLast:) keyEquivalent:@""];
    copyLast.target = self;
    [menu addItem:copyLast];

    NSMenuItem *editCfg = [[NSMenuItem alloc] initWithTitle:@"Edit config.toml…" action:@selector(onEditConfig:) keyEquivalent:@""];
    editCfg.target = self;
    [menu addItem:editCfg];

    NSMenuItem *reloadCfg = [[NSMenuItem alloc] initWithTitle:@"Reload config" action:@selector(onReloadConfig:) keyEquivalent:@"r"];
    reloadCfg.target = self;
    [menu addItem:reloadCfg];

    [menu addItem:[NSMenuItem separatorItem]];

    NSMenuItem *quit = [[NSMenuItem alloc] initWithTitle:@"Quit Cadent" action:@selector(onQuit:) keyEquivalent:@"q"];
    quit.target = self;
    [menu addItem:quit];

    _statusItem.menu = menu;
    return self;
}

- (void)rebuildModelsMenu:(NSArray<NSString *> *)ggufs
                activeLlm:(NSString *)activeLlm
            installedMask:(int32_t)mask
          downloadingText:(NSString *)dlText {
    [self.modelsSub removeAllItems];

    NSMenuItem *llmHdr = [[NSMenuItem alloc] initWithTitle:@"Local LLM (.gguf)" action:nil keyEquivalent:@""];
    llmHdr.enabled = NO;
    [self.modelsSub addItem:llmHdr];

    if (ggufs.count == 0) {
        NSMenuItem *empty = [[NSMenuItem alloc] initWithTitle:@"No .gguf models in models folder" action:nil keyEquivalent:@""];
        empty.enabled = NO;
        [self.modelsSub addItem:empty];
    } else {
        NSString *activeBase = activeLlm.lastPathComponent;
        for (NSString *fname in ggufs) {
            NSMenuItem *it = [[NSMenuItem alloc] initWithTitle:fname action:@selector(onPickLlmModel:) keyEquivalent:@""];
            it.target = self;
            it.representedObject = fname;
            if ([fname isEqualToString:activeBase] || [fname isEqualToString:activeLlm]) {
                it.state = NSControlStateValueOn;
            }
            [self.modelsSub addItem:it];
        }
    }

    [self.modelsSub addItem:[NSMenuItem separatorItem]];

    BOOL busy = (dlText.length > 0);
    NSString *dlHdrTitle = busy ? dlText : @"Download curated models";
    NSMenuItem *dlHdr = [[NSMenuItem alloc] initWithTitle:dlHdrTitle action:nil keyEquivalent:@""];
    dlHdr.enabled = NO;
    [self.modelsSub addItem:dlHdr];

    NSArray<NSArray *> *catalog = @[
        @[@"recommended", @"Recommended stack — Nemotron ANE + Qwen2.5 1.5B (1.5 GB)", @(1 << 0)],
        @[@"llm-turbo",   @"Lightweight LLM — Qwen2.5 0.5B Q4 (463 MB)",               @(1 << 1)],
        @[@"llm-q8",      @"High-precision LLM — Qwen2.5 1.5B Q8 (1.56 GB)",           @(1 << 2)],
        @[@"asr-onnx",    @"High-accuracy ASR — Nemotron 0.6B ONNX (891 MB)",          @(1 << 3)],
    ];
    for (NSArray *entry in catalog) {
        NSString *pid = entry[0];
        NSString *lbl = entry[1];
        int32_t bit = [entry[2] intValue];
        BOOL installed = ((mask & bit) != 0);
        NSString *title = installed ? [NSString stringWithFormat:@"%@ · installed", lbl] : lbl;
        NSMenuItem *it = [[NSMenuItem alloc] initWithTitle:title action:@selector(onDownloadPreset:) keyEquivalent:@""];
        it.target = self;
        it.representedObject = pid;
        it.state = installed ? NSControlStateValueOn : NSControlStateValueOff;
        it.enabled = !busy;
        [self.modelsSub addItem:it];
    }

    [self.modelsSub addItem:[NSMenuItem separatorItem]];
    NSMenuItem *openDir = [[NSMenuItem alloc] initWithTitle:@"Open models folder…" action:@selector(onOpenModelsDir:) keyEquivalent:@""];
    openDir.target = self;
    [self.modelsSub addItem:openDir];
}

- (NSImage *)cadentMarkTemplateImage {
    NSSize sz = NSMakeSize(18.0, 18.0);
    NSImage *img = [NSImage imageWithSize:sz flipped:NO drawingHandler:^BOOL(NSRect dstRect) {
        (void)dstRect;
        NSGraphicsContext *gc = [NSGraphicsContext currentContext];
        CGContextRef ctx = gc.CGContext;
        CGContextSaveGState(ctx);
        /* Two concentric acoustic arcs split by a clean 42-deg diagonal gap */
        CGContextSetStrokeColorWithColor(ctx, [[NSColor blackColor] CGColor]);
        CGContextSetLineWidth(ctx, 2.1);
        CGFloat cx = 9.0, cy = 9.0;
        CGFloat a0 = 0.78, a1 = 3.92, gap = 0.24;
        for (int ri = 0; ri < 2; ri++) {
            CGFloat r = (ri == 0) ? 6.8 : 3.5;
            CGFloat g = (ri == 0) ? gap : gap * 1.45;
            CGContextBeginPath(ctx);
            CGContextAddArc(ctx, cx, cy, r, a0 + g, a1 - g, 0);
            CGContextStrokePath(ctx);
            CGContextBeginPath(ctx);
            CGContextAddArc(ctx, cx, cy, r, a1 + g, a0 + (CGFloat)(2.0 * M_PI) - g, 0);
            CGContextStrokePath(ctx);
        }
        CGContextRestoreGState(ctx);
        return YES;
    }];
    img.template = YES;
    return img;
}

- (void)applyIconForState:(int32_t)state {
    if (state == 0) {
        self.statusItem.button.image = [self cadentMarkTemplateImage];
        self.statusItem.button.title = @"";
        return;
    }
    NSString *sym = @"waveform";
    switch (state) {
        case 1: sym = @"waveform.circle.fill"; break;
        case 2: sym = @"record.circle.fill"; break;
        case 3: sym = @"waveform.badge.magnifyingglass"; break;
        case 4: sym = @"pause.circle"; break;
        case 5: sym = @"exclamationmark.triangle"; break;
        default: sym = @"waveform"; break;
    }
    NSImage *img = [NSImage imageWithSystemSymbolName:sym accessibilityDescription:@"Cadent"];
    if (!img && state == 3) {
        img = [self cadentMarkTemplateImage];
    }
    if (img) {
        img.template = YES;
        self.statusItem.button.image = img;
        self.statusItem.button.title = @"";
    } else {
        self.statusItem.button.title = @"C";
    }
}

- (void)onOpenDashboard:(NSMenuItem *)it {
    if (self.cbs.on_open_dashboard) self.cbs.on_open_dashboard((int32_t)it.tag);
}
- (void)onToggleListen:(id)s  { (void)s; if (self.cbs.on_toggle_listening) self.cbs.on_toggle_listening(); }
- (void)onToggleLlm:(id)s     { (void)s; if (self.cbs.on_toggle_llm) self.cbs.on_toggle_llm(); }
- (void)onOpenAccessibility:(id)s { (void)s; if (self.cbs.on_open_accessibility) self.cbs.on_open_accessibility(); }
- (void)onPickMode:(NSMenuItem *)it {
    if (self.cbs.on_pick_hotkey_mode) self.cbs.on_pick_hotkey_mode((int32_t)it.tag);
}
- (void)onPickTrigger:(NSMenuItem *)it {
    NSString *spec = it.representedObject;
    if (self.cbs.on_pick_trigger && spec) self.cbs.on_pick_trigger([spec UTF8String]);
}
- (void)onRecordTrigger:(id)s { (void)s; if (self.cbs.on_record_trigger) self.cbs.on_record_trigger(); }
- (void)onPickAsr:(NSMenuItem *)it {
    if (self.cbs.on_pick_asr) self.cbs.on_pick_asr([it.title UTF8String]);
}
- (void)onPickLlmModel:(NSMenuItem *)it {
    NSString *f = it.representedObject;
    if (self.cbs.on_pick_llm_model && f) self.cbs.on_pick_llm_model([f UTF8String]);
}
- (void)onDownloadPreset:(NSMenuItem *)it {
    NSString *pid = it.representedObject;
    if (self.cbs.on_download_preset && pid) self.cbs.on_download_preset([pid UTF8String]);
}
- (void)onOpenModelsDir:(id)s { (void)s; if (self.cbs.on_open_models_dir) self.cbs.on_open_models_dir(); }
- (void)onPickPos:(NSMenuItem *)it {
    if (self.cbs.on_pick_position) self.cbs.on_pick_position((int32_t)it.tag);
}
- (void)onCopyLast:(id)s      { (void)s; if (self.cbs.on_copy_last) self.cbs.on_copy_last(); }
- (void)onEditConfig:(id)s    { (void)s; if (self.cbs.on_edit_config) self.cbs.on_edit_config(); }
- (void)onReloadConfig:(id)s  { (void)s; if (self.cbs.on_reload_config) self.cbs.on_reload_config(); }
- (void)onQuit:(id)s          { (void)s; if (self.cbs.on_quit) self.cbs.on_quit(); }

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
                       int32_t needs_accessibility,
                       int32_t hotkey_mode,
                       const char *trigger_spec,
                       const char *trigger_label,
                       const char *asr_name,
                       int32_t position,
                       const char *stats_line) {
    NSString *st = status_text ? [NSString stringWithUTF8String:status_text] : @"Ready";
    NSString *tspec = trigger_spec ? [[NSString stringWithUTF8String:trigger_spec] lowercaseString] : @"fn";
    NSString *tlbl = trigger_label ? [NSString stringWithUTF8String:trigger_label] : @"Fn";
    NSString *asr = asr_name ? [NSString stringWithUTF8String:asr_name] : @"";
    NSString *stats = stats_line ? [NSString stringWithUTF8String:stats_line] : @"";
    dispatch_async(dispatch_get_main_queue(), ^{
        if (!g_menu) return;
        [g_menu applyIconForState:state];
        g_menu.statusRow.title = st;
        if (stats.length > 0) g_menu.statsRow.title = stats;
        g_menu.axItem.hidden = (needs_accessibility == 0);
        g_menu.listenItem.state = listening ? NSControlStateValueOn : NSControlStateValueOff;
        g_menu.llmItem.state = llm_enabled ? NSControlStateValueOn : NSControlStateValueOff;

        g_menu.modeParent.title = (hotkey_mode == 1)
            ? @"Dictation mode: Toggle"
            : @"Dictation mode: Push to talk";
        for (NSMenuItem *it in g_menu.modeItems) {
            it.state = (it.tag == hotkey_mode) ? NSControlStateValueOn : NSControlStateValueOff;
        }

        g_menu.triggerParent.title = [NSString stringWithFormat:@"Trigger key: %@", tlbl];
        BOOL matchedPreset = NO;
        for (NSMenuItem *it in g_menu.triggerItems) {
            NSString *rep = it.representedObject;
            BOOL match = [rep isEqualToString:tspec];
            it.state = match ? NSControlStateValueOn : NSControlStateValueOff;
            if (match) matchedPreset = YES;
        }
        if (!matchedPreset) {
            g_menu.customTriggerItem.title = [NSString stringWithFormat:@"Custom: %@", tlbl];
            g_menu.customTriggerItem.state = NSControlStateValueOn;
            g_menu.customTriggerItem.hidden = NO;
        } else {
            g_menu.customTriggerItem.hidden = YES;
        }

        for (NSMenuItem *it in g_menu.asrItems) {
            it.state = [it.title isEqualToString:asr] ? NSControlStateValueOn : NSControlStateValueOff;
        }
        for (NSMenuItem *it in g_menu.posItems) {
            it.state = (it.tag == position) ? NSControlStateValueOn : NSControlStateValueOff;
        }
    });
}

void ff_menubar_set_models(const char *const *gguf_names,
                           int32_t gguf_count,
                           const char *active_llm,
                           int32_t installed_mask,
                           const char *downloading_text) {
    NSMutableArray<NSString *> *list = [NSMutableArray arrayWithCapacity:(NSUInteger)(gguf_count > 0 ? gguf_count : 0)];
    if (gguf_names && gguf_count > 0) {
        for (int32_t i = 0; i < gguf_count; i++) {
            if (gguf_names[i]) {
                [list addObject:[NSString stringWithUTF8String:gguf_names[i]]];
            }
        }
    }
    NSString *active = active_llm ? [NSString stringWithUTF8String:active_llm] : @"";
    NSString *dl = downloading_text ? [NSString stringWithUTF8String:downloading_text] : @"";
    dispatch_async(dispatch_get_main_queue(), ^{
        if (!g_menu) return;
        [g_menu rebuildModelsMenu:list activeLlm:active installedMask:installed_mask downloadingText:dl];
    });
}
