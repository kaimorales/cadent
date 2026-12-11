/* Surface: Workbench (DESIGN.md)
 * Supports both warm dark (#1B1913 / #14120B / #EDECEC) and warm paper light
 * (#F2F1ED / #F7F7F4 / #26251E) themes with shared #F54E00 punctuation accent,
 * #34785C state teal-green, soft rounded geometry, weight-400 SF Pro, flat chrome. */

#import <Cocoa/Cocoa.h>
#import <QuartzCore/QuartzCore.h>
#import <dispatch/dispatch.h>
#import <math.h>
#import "macos_bridge.h"

/* =========================================================================
 * Workbench color, typography & formatting helpers (DESIGN.md)
 * ========================================================================= */

static inline BOOL dw_is_dark(void) {
    return ff_theme_is_dark() != 0;
}

static inline NSColor *dw_rgb(int r, int g, int b, CGFloat a) {
    return [NSColor colorWithSRGBRed:(r / 255.0) green:(g / 255.0) blue:(b / 255.0) alpha:a];
}

static inline NSColor *dw_canvas(void) {
    return dw_is_dark() ? dw_rgb(0x1B, 0x19, 0x13, 1.0) : dw_rgb(0xF2, 0xF1, 0xED, 1.0); /* #1B1913 / #F2F1ED */
}
static inline NSColor *dw_surface(void) {
    return dw_is_dark() ? dw_rgb(0x14, 0x12, 0x0B, 1.0) : dw_rgb(0xF7, 0xF7, 0xF4, 1.0); /* #14120B / #F7F7F4 */
}
static inline NSColor *dw_nav_active(void) {
    return dw_is_dark() ? dw_rgb(0x25, 0x22, 0x1A, 1.0) : dw_rgb(0xE6, 0xE5, 0xE0, 1.0); /* active strip */
}
static inline NSColor *dw_sel_fill(void) {
    return dw_is_dark() ? dw_rgb(0x28, 0x24, 0x1C, 1.0) : dw_rgb(0xE6, 0xE5, 0xE0, 1.0); /* active tile/seg */
}
static inline NSColor *dw_input_bg(void) {
    return dw_is_dark() ? dw_rgb(0x10, 0x0F, 0x09, 1.0) : dw_rgb(0xFF, 0xFF, 0xFF, 1.0);
}
static inline NSColor *dw_ink(CGFloat a) {
    return dw_is_dark() ? dw_rgb(0xED, 0xEC, 0xEC, a) : dw_rgb(0x26, 0x25, 0x1E, a);     /* #EDECEC / #26251E */
}
static inline NSColor *dw_accent(CGFloat a) { return dw_rgb(0xF5, 0x4E, 0x00, a); }      /* #F54E00 rare */
static inline NSColor *dw_green(CGFloat a) {
    return dw_is_dark() ? dw_rgb(0x34, 0x78, 0x5C, a) : dw_rgb(0x2E, 0x7A, 0x5A, a);     /* #34785C state */
}
static inline NSColor *dw_green_hi(CGFloat a) {
    return dw_is_dark() ? dw_rgb(0x4E, 0xA8, 0x7A, a) : dw_rgb(0x25, 0x6B, 0x4D, a);
}
static inline NSColor *dw_red(CGFloat a) {
    return dw_is_dark() ? dw_rgb(0xC9, 0x4A, 0x38, a) : dw_rgb(0xC0, 0x39, 0x2B, a);
}
static inline NSColor *dw_asr_col(void) {
    return dw_is_dark() ? dw_rgb(0x9F, 0xBB, 0xE0, 0.90) : dw_rgb(0x4F, 0x7E, 0xB3, 0.92);
}
static inline NSColor *dw_llm_col(void) {
    return dw_is_dark() ? dw_rgb(0xDF, 0xA8, 0x8F, 0.90) : dw_rgb(0xC4, 0x78, 0x57, 0.92);
}
static inline NSColor *dw_inj_col(void) {
    return dw_is_dark() ? dw_rgb(0x9F, 0xC9, 0xA2, 0.90) : dw_rgb(0x4E, 0x8F, 0x64, 0.92);
}

static inline NSFont *dw_display(CGFloat sz) {
    return [NSFont systemFontOfSize:sz weight:NSFontWeightRegular];
}
static inline NSFont *dw_ui(CGFloat sz) {
    return [NSFont systemFontOfSize:sz weight:NSFontWeightRegular];
}
static inline NSFont *dw_num(CGFloat sz) {
    return [NSFont monospacedDigitSystemFontOfSize:sz weight:NSFontWeightRegular];
}

static NSAttributedString *dw_tracked(NSString *text, NSFont *font, NSColor *color, CGFloat kern) {
    if (!text) text = @"";
    return [[NSAttributedString alloc] initWithString:text attributes:@{
        NSFontAttributeName: font,
        NSForegroundColorAttributeName: color,
        NSKernAttributeName: @(kern),
    }];
}

static NSString *dw_fmt_int(long long v) {
    NSNumberFormatter *f = [[NSNumberFormatter alloc] init];
    f.numberStyle = NSNumberFormatterDecimalStyle;
    return [f stringFromNumber:@(v)] ?: [NSString stringWithFormat:@"%lld", v];
}

static NSString *dw_fmt_ts(NSString *iso) {
    if (iso.length < 16) return iso ?: @"";
    NSString *md = [iso substringWithRange:NSMakeRange(5, 5)];
    NSString *hm = [iso substringWithRange:NSMakeRange(11, 5)];
    return [NSString stringWithFormat:@"%@ %@", md, hm];
}

static NSString *dw_short_model(NSString *name) {
    if (!name || name.length == 0) return @"none";
    NSString *s = name;
    if ([s.lowercaseString hasSuffix:@".gguf"]) {
        s = [s substringToIndex:s.length - 5];
    }
    s = [s stringByReplacingOccurrencesOfString:@"-Instruct" withString:@""];
    s = [s stringByReplacingOccurrencesOfString:@"-instruct" withString:@""];
    return s;
}

static inline void dw_fill_rect(NSRect r, NSColor *color) {
    [color set];
    NSRectFillUsingOperation(r, NSCompositingOperationSourceOver);
}

/* =========================================================================
 * Core Workbench Views: Flipped Container, Card, Padded Input, Buttons,
 * Toggle Switch, Dropdown, Selectable Tile, Logo
 * ========================================================================= */

@interface DWFlippedView : NSView
@property (nonatomic, strong) NSColor *bgColor;
@end

@implementation DWFlippedView
- (BOOL)isFlipped { return YES; }
- (void)drawRect:(NSRect)dirtyRect {
    (void)dirtyRect;
    if (self.bgColor) {
        dw_fill_rect(self.bounds, self.bgColor);
    }
}
@end

@interface DWCardView : NSView
@property (nonatomic, strong) NSColor *fillColor;
@property (nonatomic, strong) NSColor *borderColor;
@property (nonatomic, assign) CGFloat cornerRadius;
@end

@implementation DWCardView
- (BOOL)isFlipped { return YES; }
- (instancetype)initWithFrame:(NSRect)frame {
    self = [super initWithFrame:frame];
    if (self) {
        _fillColor = dw_surface();
        _borderColor = dw_ink(0.10);
        _cornerRadius = 10.0;
    }
    return self;
}
- (void)drawRect:(NSRect)dirtyRect {
    (void)dirtyRect;
    NSRect b = self.bounds;
    [self.fillColor set];
    [[NSBezierPath bezierPathWithRoundedRect:b xRadius:self.cornerRadius yRadius:self.cornerRadius] fill];
    if (self.borderColor) {
        NSBezierPath *edge = [NSBezierPath bezierPathWithRoundedRect:NSInsetRect(b, 0.5, 0.5)
                                                             xRadius:fmax(0.0, self.cornerRadius - 0.5)
                                                             yRadius:fmax(0.0, self.cornerRadius - 0.5)];
        edge.lineWidth = 1.0;
        [self.borderColor set];
        [edge stroke];
    }
}
@end

/* Optically vertically-centered, horizontally-padded flat text field cell */
@interface DWPaddedTextFieldCell : NSTextFieldCell
@end

@implementation DWPaddedTextFieldCell
- (NSRect)dw_adjustedRectForBounds:(NSRect)rect {
    CGFloat lineH = self.font ? ceil(self.font.ascender - self.font.descender + self.font.leading) : 16.0;
    CGFloat padY = floor(fmax(2.0, (rect.size.height - lineH) * 0.5));
    return NSMakeRect(rect.origin.x + 9.0,
                      rect.origin.y + padY,
                      fmax(10.0, rect.size.width - 18.0),
                      fmax(lineH, rect.size.height - padY * 2.0));
}
- (NSRect)drawingRectForBounds:(NSRect)rect {
    return [self dw_adjustedRectForBounds:rect];
}
- (NSRect)titleRectForBounds:(NSRect)rect {
    return [self dw_adjustedRectForBounds:rect];
}
- (void)editWithFrame:(NSRect)rect inView:(NSView *)controlView editor:(NSText *)textObj delegate:(id)delegate event:(NSEvent *)event {
    [super editWithFrame:[self dw_adjustedRectForBounds:rect] inView:controlView editor:textObj delegate:delegate event:event];
}
- (void)selectWithFrame:(NSRect)rect inView:(NSView *)controlView editor:(NSText *)textObj delegate:(id)delegate start:(NSInteger)selStart length:(NSInteger)selLength {
    [super selectWithFrame:[self dw_adjustedRectForBounds:rect] inView:controlView editor:textObj delegate:delegate start:selStart length:selLength];
}
@end

static NSTextField *dw_make_input(NSRect f, NSString *placeholder) {
    NSTextField *tf = [[NSTextField alloc] initWithFrame:f];
    DWPaddedTextFieldCell *cell = [[DWPaddedTextFieldCell alloc] initTextCell:@""];
    cell.editable = YES;
    cell.selectable = YES;
    cell.scrollable = YES;
    cell.usesSingleLineMode = YES;
    cell.lineBreakMode = NSLineBreakByTruncatingTail;
    cell.drawsBackground = NO;
    cell.bordered = NO;
    cell.bezeled = NO;
    cell.focusRingType = NSFocusRingTypeNone;
    cell.font = dw_ui(12.5);
    cell.textColor = dw_ink(0.94);
    cell.placeholderAttributedString = [[NSAttributedString alloc]
        initWithString:(placeholder ?: @"")
            attributes:@{
                NSFontAttributeName: dw_ui(12.5),
                NSForegroundColorAttributeName: dw_ink(0.38),
            }];
    tf.cell = cell;
    tf.wantsLayer = YES;
    tf.layer.backgroundColor = [dw_input_bg() CGColor];
    tf.layer.cornerRadius = 7.0;
    tf.layer.borderWidth = 1.0;
    tf.layer.borderColor = [dw_ink(0.15) CGColor];
    return tf;
}

typedef enum {
    DWBtnSecondary = 0,
    DWBtnPrimary = 1,
    DWBtnDangerQuiet = 2,
    DWBtnGhost = 3,
} DWBtnStyle;

@interface DWButton : NSControl
@property (nonatomic, copy) NSString *label;
@property (nonatomic, assign) DWBtnStyle style;
@property (nonatomic, assign) BOOL hovered;
@property (nonatomic, assign) BOOL pressed;
@property (nonatomic, assign) BOOL activeState;
@property (nonatomic, copy) void (^onClick)(void);
@end

@implementation DWButton
- (instancetype)initWithFrame:(NSRect)f label:(NSString *)lbl style:(DWBtnStyle)st {
    self = [super initWithFrame:f];
    if (self) {
        _label = [lbl copy];
        _style = st;
    }
    return self;
}
- (void)updateTrackingAreas {
    [super updateTrackingAreas];
    for (NSTrackingArea *a in [self.trackingAreas copy]) [self removeTrackingArea:a];
    NSTrackingAreaOptions opts = NSTrackingMouseEnteredAndExited | NSTrackingActiveInActiveApp | NSTrackingInVisibleRect;
    [self addTrackingArea:[[NSTrackingArea alloc] initWithRect:self.bounds options:opts owner:self userInfo:nil]];
}
- (void)mouseEntered:(NSEvent *)e { (void)e; self.hovered = YES; [self setNeedsDisplay:YES]; }
- (void)mouseExited:(NSEvent *)e  { (void)e; self.hovered = NO; self.pressed = NO; [self setNeedsDisplay:YES]; }
- (void)mouseDown:(NSEvent *)e    { (void)e; if (!self.enabled) return; self.pressed = YES; [self setNeedsDisplay:YES]; }
- (void)mouseUp:(NSEvent *)e {
    if (!self.enabled) return;
    NSPoint p = [self convertPoint:e.locationInWindow fromView:nil];
    BOOL inside = NSPointInRect(p, self.bounds);
    self.pressed = NO;
    [self setNeedsDisplay:YES];
    if (inside && self.onClick) self.onClick();
}
- (void)drawRect:(NSRect)dirtyRect {
    (void)dirtyRect;
    NSRect b = self.bounds;
    NSColor *bg = nil;
    NSColor *bd = nil;
    NSColor *fg = dw_ink(self.enabled ? 0.90 : 0.35);

    if (self.style == DWBtnPrimary) {
        CGFloat a = !self.enabled ? 0.22 : (self.pressed ? 0.80 : (self.hovered ? 1.0 : 0.92));
        bg = dw_ink(a);
        fg = dw_surface();
    } else if (self.style == DWBtnDangerQuiet) {
        bg = dw_red(self.pressed ? 0.24 : (self.hovered ? 0.16 : 0.09));
        bd = dw_red(self.hovered ? 0.44 : 0.26);
        fg = dw_red(self.enabled ? 0.94 : 0.40);
    } else if (self.style == DWBtnGhost) {
        bg = self.activeState ? dw_nav_active() : (self.hovered ? dw_ink(0.05) : [NSColor clearColor]);
        fg = self.activeState ? dw_ink(0.98) : dw_ink(self.hovered ? 0.88 : 0.60);
    } else {
        bg = self.activeState ? dw_sel_fill() : (self.pressed ? dw_ink(0.09) : (self.hovered ? dw_ink(0.05) : dw_surface()));
        bd = self.activeState ? dw_ink(0.32) : dw_ink(self.hovered ? 0.22 : 0.14);
        fg = self.activeState ? dw_ink(0.98) : dw_ink(self.enabled ? 0.82 : 0.35);
    }

    if (bg) {
        [bg set];
        [[NSBezierPath bezierPathWithRoundedRect:b xRadius:7.0 yRadius:7.0] fill];
    }
    if (bd) {
        NSBezierPath *edge = [NSBezierPath bezierPathWithRoundedRect:NSInsetRect(b, 0.5, 0.5) xRadius:6.5 yRadius:6.5];
        edge.lineWidth = 1.0;
        [bd set];
        [edge stroke];
    }

    NSMutableParagraphStyle *ps = [[NSMutableParagraphStyle alloc] init];
    ps.lineBreakMode = NSLineBreakByTruncatingTail;
    ps.alignment = (self.style == DWBtnGhost) ? NSTextAlignmentLeft : NSTextAlignmentCenter;

    NSDictionary *attrs = @{
        NSFontAttributeName: dw_ui(12.5),
        NSForegroundColorAttributeName: fg,
        NSParagraphStyleAttributeName: ps,
    };
    NSSize sz = [self.label sizeWithAttributes:@{ NSFontAttributeName: dw_ui(12.5) }];
    CGFloat ty = round((b.size.height - sz.height) * 0.5);
    NSRect textRect;
    if (self.style == DWBtnGhost) {
        textRect = NSMakeRect(12.0, ty, fmax(10.0, b.size.width - 20.0), ceil(sz.height));
    } else if (self.style == DWBtnSecondary && self.activeState) {
        CGFloat dotD = 5.0;
        CGFloat dotGap = 6.0;
        CGFloat availW = fmax(10.0, b.size.width - 16.0);
        CGFloat textW = fmin(ceil(sz.width), fmax(10.0, availW - dotD - dotGap));
        CGFloat totalW = dotD + dotGap + textW;
        CGFloat startX = round((b.size.width - totalW) * 0.5);
        [dw_accent(0.95) set];
        [[NSBezierPath bezierPathWithOvalInRect:NSMakeRect(startX, floor((b.size.height - dotD) * 0.5), dotD, dotD)] fill];
        ps.alignment = NSTextAlignmentLeft;
        textRect = NSMakeRect(startX + dotD + dotGap, ty, textW, ceil(sz.height));
    } else {
        textRect = NSMakeRect(8.0, ty, fmax(10.0, b.size.width - 16.0), ceil(sz.height));
    }
    [self.label drawWithRect:textRect options:NSStringDrawingUsesLineFragmentOrigin | NSStringDrawingTruncatesLastVisibleLine attributes:attrs];
}
@end

/* Flat Workbench Toggle Switch (state green #34785C on, warm dark track off) */
@interface DWToggleSwitch : NSControl
@property (nonatomic, assign) BOOL on;
@property (nonatomic, assign) BOOL hovered;
@property (nonatomic, copy) void (^onToggle)(BOOL newVal);
@end

@implementation DWToggleSwitch
- (instancetype)initWithFrame:(NSRect)f on:(BOOL)on {
    self = [super initWithFrame:f];
    if (self) { _on = on; }
    return self;
}
- (void)updateTrackingAreas {
    [super updateTrackingAreas];
    for (NSTrackingArea *a in [self.trackingAreas copy]) [self removeTrackingArea:a];
    NSTrackingAreaOptions opts = NSTrackingMouseEnteredAndExited | NSTrackingActiveInActiveApp | NSTrackingInVisibleRect;
    [self addTrackingArea:[[NSTrackingArea alloc] initWithRect:self.bounds options:opts owner:self userInfo:nil]];
}
- (void)mouseEntered:(NSEvent *)e { (void)e; self.hovered = YES; [self setNeedsDisplay:YES]; }
- (void)mouseExited:(NSEvent *)e  { (void)e; self.hovered = NO; [self setNeedsDisplay:YES]; }
- (void)mouseUp:(NSEvent *)e {
    NSPoint p = [self convertPoint:e.locationInWindow fromView:nil];
    if (NSPointInRect(p, self.bounds)) {
        self.on = !self.on;
        [self setNeedsDisplay:YES];
        if (self.onToggle) self.onToggle(self.on);
    }
}
- (void)drawRect:(NSRect)dirtyRect {
    (void)dirtyRect;
    CGFloat w = 36.0, h = 20.0;
    NSRect track = NSMakeRect(round((self.bounds.size.width - w) * 0.5),
                              round((self.bounds.size.height - h) * 0.5), w, h);
    NSColor *offBg = dw_is_dark() ? dw_nav_active() : dw_rgb(0xD6, 0xD3, 0xCB, 1.0);
    NSColor *bg = self.on ? dw_green(self.hovered ? 1.0 : 0.92) : offBg;
    NSColor *bd = self.on ? dw_green_hi(0.55) : dw_ink(self.hovered ? 0.26 : 0.16);
    [bg set];
    [[NSBezierPath bezierPathWithRoundedRect:track xRadius:10.0 yRadius:10.0] fill];
    NSBezierPath *edge = [NSBezierPath bezierPathWithRoundedRect:NSInsetRect(track, 0.5, 0.5) xRadius:9.5 yRadius:9.5];
    edge.lineWidth = 1.0;
    [bd set];
    [edge stroke];

    CGFloat d = 14.0;
    CGFloat kx = self.on ? (NSMaxX(track) - d - 3.0) : (NSMinX(track) + 3.0);
    CGFloat ky = NSMinY(track) + 3.0;
    NSColor *knob = self.on ? dw_rgb(0xFF, 0xFF, 0xFF, 0.98)
                            : (dw_is_dark() ? dw_ink(0.72) : dw_rgb(0xFF, 0xFF, 0xFF, 0.96));
    [knob set];
    [[NSBezierPath bezierPathWithOvalInRect:NSMakeRect(kx, ky, d, d)] fill];
}
@end

/* Flat Workbench 4px Dropdown (pops a native NSMenu without Aqua bevel chrome) */
@interface DWDropdownButton : NSControl
@property (nonatomic, copy) NSArray<NSString *> *items;
@property (nonatomic, assign) NSInteger selectedIndex;
@property (nonatomic, assign) BOOL hovered;
@property (nonatomic, copy) void (^onSelect)(NSInteger index, NSString *title);
@end

@implementation DWDropdownButton
- (instancetype)initWithFrame:(NSRect)f {
    self = [super initWithFrame:f];
    if (self) { _items = @[]; _selectedIndex = 0; }
    return self;
}
- (void)updateTrackingAreas {
    [super updateTrackingAreas];
    for (NSTrackingArea *a in [self.trackingAreas copy]) [self removeTrackingArea:a];
    NSTrackingAreaOptions opts = NSTrackingMouseEnteredAndExited | NSTrackingActiveInActiveApp | NSTrackingInVisibleRect;
    [self addTrackingArea:[[NSTrackingArea alloc] initWithRect:self.bounds options:opts owner:self userInfo:nil]];
}
- (void)mouseEntered:(NSEvent *)e { (void)e; self.hovered = YES; [self setNeedsDisplay:YES]; }
- (void)mouseExited:(NSEvent *)e  { (void)e; self.hovered = NO; [self setNeedsDisplay:YES]; }
- (void)mouseDown:(NSEvent *)e {
    (void)e;
    if (!self.enabled || self.items.count == 0) return;
    NSMenu *menu = [[NSMenu alloc] initWithTitle:@""];
    for (NSInteger i = 0; i < (NSInteger)self.items.count; i++) {
        NSMenuItem *mi = [[NSMenuItem alloc] initWithTitle:self.items[(NSUInteger)i]
                                                    action:@selector(onMenuPick:)
                                             keyEquivalent:@""];
        mi.target = self;
        mi.tag = i;
        mi.state = (i == self.selectedIndex) ? NSControlStateValueOn : NSControlStateValueOff;
        [menu addItem:mi];
    }
    [menu popUpMenuPositioningItem:nil atLocation:NSMakePoint(0, self.bounds.size.height + 4.0) inView:self];
}
- (void)onMenuPick:(NSMenuItem *)sender {
    self.selectedIndex = sender.tag;
    [self setNeedsDisplay:YES];
    if (self.onSelect && sender.tag >= 0 && sender.tag < (NSInteger)self.items.count) {
        self.onSelect(sender.tag, self.items[(NSUInteger)sender.tag]);
    }
}
- (void)drawRect:(NSRect)dirtyRect {
    (void)dirtyRect;
    NSRect b = self.bounds;
    [dw_input_bg() set];
    [[NSBezierPath bezierPathWithRoundedRect:b xRadius:7.0 yRadius:7.0] fill];
    NSBezierPath *edge = [NSBezierPath bezierPathWithRoundedRect:NSInsetRect(b, 0.5, 0.5) xRadius:6.5 yRadius:6.5];
    edge.lineWidth = 1.0;
    [dw_ink(self.hovered ? 0.26 : 0.15) set];
    [edge stroke];

    NSString *title = (self.selectedIndex >= 0 && self.selectedIndex < (NSInteger)self.items.count)
                        ? self.items[(NSUInteger)self.selectedIndex] : @"";
    NSFont *font = dw_ui(12.5);
    NSMutableParagraphStyle *ps = [[NSMutableParagraphStyle alloc] init];
    ps.lineBreakMode = NSLineBreakByTruncatingTail;
    NSDictionary *attrs = @{
        NSFontAttributeName: font,
        NSForegroundColorAttributeName: dw_ink(self.enabled ? 0.90 : 0.42),
        NSParagraphStyleAttributeName: ps,
    };
    NSSize sz = [title sizeWithAttributes:@{ NSFontAttributeName: font }];
    CGFloat ty = round((b.size.height - sz.height) * 0.5);
    [title drawWithRect:NSMakeRect(10.0, ty, fmax(10.0, b.size.width - 30.0), ceil(sz.height))
                options:NSStringDrawingUsesLineFragmentOrigin | NSStringDrawingTruncatesLastVisibleLine
             attributes:attrs];

    /* Crisp minimal downward chevron */
    CGFloat cx = b.size.width - 14.0;
    CGFloat cy = b.size.height * 0.5;
    NSBezierPath *chev = [NSBezierPath bezierPath];
    [chev moveToPoint:NSMakePoint(cx - 3.5, cy + 1.5)];
    [chev lineToPoint:NSMakePoint(cx, cy - 2.0)];
    [chev lineToPoint:NSMakePoint(cx + 3.5, cy + 1.5)];
    chev.lineWidth = 1.25;
    chev.lineCapStyle = NSLineCapStyleRound;
    chev.lineJoinStyle = NSLineJoinStyleRound;
    [dw_ink(0.55) set];
    [chev stroke];
}
@end

/* 2-line Selectable Engine Tile (Title + Mono spec + rare #F54E00 active dot) */
@interface DWSelectableTile : NSControl
@property (nonatomic, copy) NSString *titleText;
@property (nonatomic, copy) NSString *subText;
@property (nonatomic, assign) BOOL activeState;
@property (nonatomic, assign) BOOL hovered;
@property (nonatomic, copy) void (^onClick)(void);
@end

@implementation DWSelectableTile
- (instancetype)initWithFrame:(NSRect)f title:(NSString *)t sub:(NSString *)s active:(BOOL)a {
    self = [super initWithFrame:f];
    if (self) { _titleText = [t copy]; _subText = [s copy]; _activeState = a; }
    return self;
}
- (void)updateTrackingAreas {
    [super updateTrackingAreas];
    for (NSTrackingArea *a in [self.trackingAreas copy]) [self removeTrackingArea:a];
    NSTrackingAreaOptions opts = NSTrackingMouseEnteredAndExited | NSTrackingActiveInActiveApp | NSTrackingInVisibleRect;
    [self addTrackingArea:[[NSTrackingArea alloc] initWithRect:self.bounds options:opts owner:self userInfo:nil]];
}
- (void)mouseEntered:(NSEvent *)e { (void)e; self.hovered = YES; [self setNeedsDisplay:YES]; }
- (void)mouseExited:(NSEvent *)e  { (void)e; self.hovered = NO; [self setNeedsDisplay:YES]; }
- (void)mouseUp:(NSEvent *)e {
    NSPoint p = [self convertPoint:e.locationInWindow fromView:nil];
    if (NSPointInRect(p, self.bounds) && self.onClick) self.onClick();
}
- (void)drawRect:(NSRect)dirtyRect {
    (void)dirtyRect;
    NSRect b = self.bounds;
    NSColor *bg = self.activeState ? dw_sel_fill() : (self.hovered ? dw_ink(0.04) : dw_input_bg());
    NSColor *bd = self.activeState ? dw_ink(0.32) : dw_ink(self.hovered ? 0.22 : 0.12);
    [bg set];
    [[NSBezierPath bezierPathWithRoundedRect:b xRadius:8.0 yRadius:8.0] fill];
    NSBezierPath *edge = [NSBezierPath bezierPathWithRoundedRect:NSInsetRect(b, 0.5, 0.5) xRadius:7.5 yRadius:7.5];
    edge.lineWidth = 1.0;
    [bd set];
    [edge stroke];

    /* Top-right status dot (non-flipped NSControl: higher Y = top) */
    NSRect dotR = NSMakeRect(b.size.width - 14.0, b.size.height - 14.0, 5.5, 5.5);
    if (self.activeState) {
        [dw_accent(0.95) set];
        [[NSBezierPath bezierPathWithOvalInRect:dotR] fill];
    } else {
        [dw_ink(0.18) set];
        NSBezierPath *dp = [NSBezierPath bezierPathWithOvalInRect:dotR];
        dp.lineWidth = 1.0;
        [dp stroke];
    }

    NSMutableParagraphStyle *ps = [[NSMutableParagraphStyle alloc] init];
    ps.lineBreakMode = NSLineBreakByTruncatingTail;
    NSDictionary *tAttrs = @{
        NSFontAttributeName: dw_ui(12.5),
        NSForegroundColorAttributeName: self.activeState ? dw_ink(0.98) : dw_ink(0.84),
        NSParagraphStyleAttributeName: ps,
    };
    NSDictionary *sAttrs = @{
        NSFontAttributeName: dw_num(11.0),
        NSForegroundColorAttributeName: self.activeState ? dw_ink(0.62) : dw_ink(0.44),
        NSParagraphStyleAttributeName: ps,
    };
    [self.titleText drawWithRect:NSMakeRect(10.0, b.size.height - 23.0, b.size.width - 26.0, 16.0)
                         options:NSStringDrawingUsesLineFragmentOrigin | NSStringDrawingTruncatesLastVisibleLine
                      attributes:tAttrs];
    [self.subText drawWithRect:NSMakeRect(10.0, 8.0, b.size.width - 20.0, 14.0)
                       options:NSStringDrawingUsesLineFragmentOrigin | NSStringDrawingTruncatesLastVisibleLine
                    attributes:sAttrs];
}
@end

/* Monochrome Cadent acoustic-ring mark */
@interface DWLogoView : NSView
@end
@implementation DWLogoView
- (void)drawRect:(NSRect)dirtyRect {
    (void)dirtyRect;
    CGContextRef ctx = [NSGraphicsContext currentContext].CGContext;
    CGContextSaveGState(ctx);
    CGContextSetStrokeColorWithColor(ctx, [dw_ink(0.94) CGColor]);
    CGContextSetLineWidth(ctx, 2.0);
    CGFloat cx = self.bounds.size.width * 0.5;
    CGFloat cy = self.bounds.size.height * 0.5;
    CGFloat a0 = 0.78, a1 = 3.92, gap = 0.24;
    for (int ri = 0; ri < 2; ri++) {
        CGFloat r = (ri == 0) ? 7.2 : 3.7;
        CGFloat g = (ri == 0) ? gap : gap * 1.45;
        CGContextBeginPath(ctx);
        CGContextAddArc(ctx, cx, cy, r, a0 + g, a1 - g, 0);
        CGContextStrokePath(ctx);
        CGContextBeginPath(ctx);
        CGContextAddArc(ctx, cx, cy, r, a1 + g, a0 + (CGFloat)(2.0 * M_PI) - g, 0);
        CGContextStrokePath(ctx);
    }
    CGContextRestoreGState(ctx);
}
@end

/* =========================================================================
 * Custom Workbench Charts (14-day activity bars + Latency breakdown bar)
 * ========================================================================= */

@interface DWActivityChartView : NSView
@property (nonatomic, copy) NSArray<NSDictionary *> *daily;
@property (nonatomic, assign) NSInteger hoverIdx;
@property (nonatomic, copy) void (^onHoverText)(NSString *text);
@end

@implementation DWActivityChartView
- (instancetype)initWithFrame:(NSRect)f {
    self = [super initWithFrame:f];
    if (self) { _hoverIdx = -1; }
    return self;
}
- (void)updateTrackingAreas {
    [super updateTrackingAreas];
    for (NSTrackingArea *a in [self.trackingAreas copy]) [self removeTrackingArea:a];
    NSTrackingAreaOptions opts = NSTrackingMouseMoved | NSTrackingMouseEnteredAndExited | NSTrackingActiveInActiveApp | NSTrackingInVisibleRect;
    [self addTrackingArea:[[NSTrackingArea alloc] initWithRect:self.bounds options:opts owner:self userInfo:nil]];
}
- (void)notifyHover {
    if (!self.onHoverText) return;
    NSInteger n = (NSInteger)self.daily.count;
    if (self.hoverIdx >= 0 && self.hoverIdx < n) {
        NSDictionary *hd = self.daily[(NSUInteger)self.hoverIdx];
        self.onHoverText([NSString stringWithFormat:@"%@ · %@ words · %lld dictations",
                          hd[@"label"], dw_fmt_int([hd[@"words"] longLongValue]), [hd[@"sessions"] longLongValue]]);
    } else {
        self.onHoverText(nil);
    }
}
- (void)mouseMoved:(NSEvent *)e {
    NSPoint p = [self convertPoint:e.locationInWindow fromView:nil];
    NSInteger n = (NSInteger)self.daily.count;
    if (n <= 0) return;
    CGFloat left = 4.0, right = self.bounds.size.width - 4.0;
    CGFloat slot = (right - left) / (CGFloat)n;
    NSInteger idx = (NSInteger)floor((p.x - left) / slot);
    if (idx < 0 || idx >= n) idx = -1;
    if (idx != self.hoverIdx) {
        self.hoverIdx = idx;
        [self notifyHover];
        [self setNeedsDisplay:YES];
    }
}
- (void)mouseExited:(NSEvent *)e {
    (void)e;
    if (self.hoverIdx != -1) {
        self.hoverIdx = -1;
        [self notifyHover];
        [self setNeedsDisplay:YES];
    }
}
- (void)drawRect:(NSRect)dirtyRect {
    (void)dirtyRect;
    NSRect b = self.bounds;
    NSInteger n = (NSInteger)self.daily.count;
    if (n <= 0) return;

    long long maxW = 1;
    for (NSDictionary *d in self.daily) {
        long long w = [d[@"words"] longLongValue];
        if (w > maxW) maxW = w;
    }

    CGFloat topPad = 6.0;
    CGFloat botPad = 20.0;
    CGFloat chartH = fmax(24.0, b.size.height - topPad - botPad);
    CGFloat left = 4.0;
    CGFloat usableW = b.size.width - 8.0;
    CGFloat slot = usableW / (CGFloat)n;
    CGFloat barW = fmin(22.0, fmax(6.0, floor(slot - 12.0)));

    /* Whisper-quiet 1px baseline hairline + mid reference line */
    dw_fill_rect(NSMakeRect(left, botPad, usableW, 1.0), dw_ink(0.10));
    dw_fill_rect(NSMakeRect(left, botPad + floor(chartH * 0.5), usableW, 1.0), dw_ink(0.04));

    NSDictionary *lblAttrs = @{
        NSFontAttributeName: dw_num(10.5),
        NSForegroundColorAttributeName: dw_ink(0.44),
    };

    for (NSInteger i = 0; i < n; i++) {
        NSDictionary *d = self.daily[(NSUInteger)i];
        long long w = [d[@"words"] longLongValue];
        CGFloat frac = (CGFloat)w / (CGFloat)maxW;
        CGFloat h = (w > 0) ? fmax(4.0, round(frac * chartH)) : 3.0;
        CGFloat x = left + i * slot + floor((slot - barW) * 0.5);
        BOOL isToday = (i == n - 1);
        BOOL isHot = (i == self.hoverIdx);

        if (w == 0) {
            [dw_ink(isHot ? 0.20 : 0.08) set];
        } else if (isHot) {
            [dw_ink(0.98) set];
        } else {
            [dw_ink(isToday ? 0.80 : 0.45) set];
        }
        NSRect barRect = NSMakeRect(x, botPad + 1.0, barW, h);
        [[NSBezierPath bezierPathWithRoundedRect:barRect xRadius:4.0 yRadius:4.0] fill];

        /* Rare Workbench #F54E00 punctuation cap on today's active bar */
        if (isToday && w > 0) {
            [NSGraphicsContext saveGraphicsState];
            [[NSBezierPath bezierPathWithRoundedRect:barRect xRadius:4.0 yRadius:4.0] addClip];
            dw_fill_rect(NSMakeRect(x, botPad + 1.0 + h - 3.0, barW, 3.0), dw_accent(0.95));
            [NSGraphicsContext restoreGraphicsState];
        }

        if (i == 0 || i == n / 2 || i == n - 1) {
            NSString *lbl = isToday ? @"Today" : (d[@"label"] ?: @"");
            NSSize lsz = [lbl sizeWithAttributes:lblAttrs];
            CGFloat lx = fmax(left, fmin(b.size.width - lsz.width - 4.0, x + (barW - lsz.width) * 0.5));
            [lbl drawAtPoint:NSMakePoint(lx, 3.0) withAttributes:lblAttrs];
        }
    }
}
@end

@interface DWLatencyBarView : NSView
@property (nonatomic, assign) double asrMs;
@property (nonatomic, assign) double llmMs;
@property (nonatomic, assign) double injectMs;
@end

@implementation DWLatencyBarView
- (void)drawRect:(NSRect)dirtyRect {
    (void)dirtyRect;
    NSRect b = self.bounds;
    double sum = self.asrMs + self.llmMs + self.injectMs;
    CGFloat barH = 8.0;
    CGFloat barY = b.size.height - barH - 1.0;
    NSRect track = NSMakeRect(0, barY, b.size.width, barH);
    NSBezierPath *clip = [NSBezierPath bezierPathWithRoundedRect:track xRadius:4.0 yRadius:4.0];

    [dw_ink(0.08) set];
    [clip fill];

    if (sum > 0.1) {
        [NSGraphicsContext saveGraphicsState];
        [clip addClip];
        CGFloat gap = 1.5;
        CGFloat avail = fmax(0.0, b.size.width - gap * 2.0);
        CGFloat wAsr = round((CGFloat)(self.asrMs / sum) * avail);
        CGFloat wLlm = round((CGFloat)(self.llmMs / sum) * avail);
        CGFloat wInj = fmax(2.0, avail - wAsr - wLlm);
        dw_fill_rect(NSMakeRect(0, barY, wAsr, barH), dw_asr_col());
        dw_fill_rect(NSMakeRect(wAsr + gap, barY, wLlm, barH), dw_llm_col());
        dw_fill_rect(NSMakeRect(wAsr + gap + wLlm + gap, barY, wInj, barH), dw_inj_col());
        [NSGraphicsContext restoreGraphicsState];
    }

    NSArray *items = @[
        @[dw_asr_col(), [NSString stringWithFormat:@"ASR %.1f ms", self.asrMs]],
        @[dw_llm_col(), [NSString stringWithFormat:@"LLM %.1f ms", self.llmMs]],
        @[dw_inj_col(), [NSString stringWithFormat:@"Insert %.1f ms", self.injectMs]],
    ];
    CGFloat x = 0.0;
    NSDictionary *attrs = @{
        NSFontAttributeName: dw_num(11.5),
        NSForegroundColorAttributeName: dw_ink(0.58),
    };
    for (NSArray *pair in items) {
        NSColor *c = pair[0];
        NSString *txt = pair[1];
        NSSize tsz = [txt sizeWithAttributes:attrs];
        [c set];
        [[NSBezierPath bezierPathWithRoundedRect:NSMakeRect(x, floor((tsz.height - 6.0) * 0.5), 6.0, 6.0) xRadius:3.0 yRadius:3.0] fill];
        [txt drawAtPoint:NSMakePoint(x + 10.0, 0.0) withAttributes:attrs];
        x += 10.0 + tsz.width + 20.0;
    }
}
@end

/* =========================================================================
 * Workbench History Table Row Cell
 * ========================================================================= */

@interface DWHistoryRowCell : NSTableCellView
@property (nonatomic, strong) NSTextField *previewLabel;
@property (nonatomic, strong) NSTextField *metaLabel;
@property (nonatomic, strong) NSTextField *latLabel;
@property (nonatomic, assign) BOOL rowSelected;
@property (nonatomic, assign) BOOL isLastRow;
@end

@implementation DWHistoryRowCell
- (instancetype)initWithFrame:(NSRect)f {
    self = [super initWithFrame:f];
    if (self) {
        _previewLabel = [NSTextField labelWithString:@""];
        _previewLabel.font = dw_ui(13.0);
        _previewLabel.textColor = dw_ink(0.92);
        _previewLabel.lineBreakMode = NSLineBreakByTruncatingTail;
        _previewLabel.maximumNumberOfLines = 1;
        [self addSubview:_previewLabel];

        _metaLabel = [NSTextField labelWithString:@""];
        _metaLabel.font = dw_num(11.0);
        _metaLabel.textColor = dw_ink(0.46);
        _metaLabel.lineBreakMode = NSLineBreakByTruncatingTail;
        _metaLabel.maximumNumberOfLines = 1;
        [self addSubview:_metaLabel];

        _latLabel = [NSTextField labelWithString:@""];
        _latLabel.font = dw_num(11.0);
        _latLabel.textColor = dw_ink(0.58);
        _latLabel.alignment = NSTextAlignmentRight;
        [self addSubview:_latLabel];
    }
    return self;
}
- (void)layout {
    [super layout];
    CGFloat w = self.bounds.size.width;
    CGFloat h = self.bounds.size.height;
    self.previewLabel.frame = NSMakeRect(14.0, h - 27.0, w - 28.0, 18.0);
    self.metaLabel.frame = NSMakeRect(14.0, 9.0, w - 76.0, 14.0);
    self.latLabel.frame = NSMakeRect(w - 60.0, 9.0, 46.0, 14.0);
}
- (void)drawRect:(NSRect)dirtyRect {
    (void)dirtyRect;
    if (self.rowSelected) {
        [dw_nav_active() set];
        [[NSBezierPath bezierPathWithRoundedRect:NSInsetRect(self.bounds, 6.0, 3.0) xRadius:7.0 yRadius:7.0] fill];
    }
    if (!self.isLastRow && !self.rowSelected) {
        dw_fill_rect(NSMakeRect(14.0, 0.0, self.bounds.size.width - 28.0, 1.0), dw_ink(0.06));
    }
}
@end

/* =========================================================================
 * Scrollable Read-Only Workbench Text Inspector
 * ========================================================================= */

static NSScrollView *dw_make_text_box(NSRect frame, NSFont *font, NSColor *color, NSTextView **outView) {
    NSScrollView *sv = [[NSScrollView alloc] initWithFrame:frame];
    sv.hasVerticalScroller = YES;
    sv.autohidesScrollers = YES;
    sv.drawsBackground = NO;
    sv.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;

    NSTextView *tv = [[NSTextView alloc] initWithFrame:NSMakeRect(0, 0, frame.size.width, frame.size.height)];
    tv.editable = NO;
    tv.selectable = YES;
    tv.drawsBackground = NO;
    tv.font = font;
    tv.textColor = color;
    tv.textContainerInset = NSMakeSize(12.0, 12.0);
    NSMutableParagraphStyle *ps = [[NSMutableParagraphStyle alloc] init];
    ps.lineSpacing = 4.0;
    tv.defaultParagraphStyle = ps;
    tv.verticallyResizable = YES;
    tv.horizontallyResizable = NO;
    tv.autoresizingMask = NSViewWidthSizable;
    tv.textContainer.widthTracksTextView = YES;
    sv.documentView = tv;
    if (outView) *outView = tv;
    return sv;
}

/* Compact 3-segment theme switcher (Auto / Light / Dark) */
@interface DWThemeSegView : NSView
@property (nonatomic, copy) NSString *activeTheme; /* "system" | "light" | "dark" */
@property (nonatomic, assign) NSInteger hoverIdx;
@property (nonatomic, copy) void (^onPick)(NSString *theme);
@end

@implementation DWThemeSegView
- (instancetype)initWithFrame:(NSRect)f {
    self = [super initWithFrame:f];
    if (self) { _activeTheme = @"system"; _hoverIdx = -1; }
    return self;
}
- (void)updateTrackingAreas {
    [super updateTrackingAreas];
    for (NSTrackingArea *a in [self.trackingAreas copy]) [self removeTrackingArea:a];
    NSTrackingAreaOptions opts = NSTrackingMouseMoved | NSTrackingMouseEnteredAndExited | NSTrackingActiveInActiveApp | NSTrackingInVisibleRect;
    [self addTrackingArea:[[NSTrackingArea alloc] initWithRect:self.bounds options:opts owner:self userInfo:nil]];
}
- (NSInteger)indexAtPoint:(NSPoint)p {
    if (!NSPointInRect(p, self.bounds)) return -1;
    NSInteger idx = (NSInteger)floor(p.x / (self.bounds.size.width / 3.0));
    return (idx >= 0 && idx < 3) ? idx : -1;
}
- (void)mouseMoved:(NSEvent *)e {
    NSInteger idx = [self indexAtPoint:[self convertPoint:e.locationInWindow fromView:nil]];
    if (idx != self.hoverIdx) { self.hoverIdx = idx; [self setNeedsDisplay:YES]; }
}
- (void)mouseExited:(NSEvent *)e {
    (void)e;
    if (self.hoverIdx != -1) { self.hoverIdx = -1; [self setNeedsDisplay:YES]; }
}
- (void)mouseUp:(NSEvent *)e {
    NSInteger idx = [self indexAtPoint:[self convertPoint:e.locationInWindow fromView:nil]];
    if (idx < 0 || !self.onPick) return;
    NSArray<NSString *> *vals = @[@"system", @"light", @"dark"];
    self.activeTheme = vals[(NSUInteger)idx];
    [self setNeedsDisplay:YES];
    self.onPick(self.activeTheme);
}
- (void)drawRect:(NSRect)dirtyRect {
    (void)dirtyRect;
    NSRect b = self.bounds;
    [dw_canvas() set];
    [[NSBezierPath bezierPathWithRoundedRect:b xRadius:7.0 yRadius:7.0] fill];
    NSBezierPath *edge = [NSBezierPath bezierPathWithRoundedRect:NSInsetRect(b, 0.5, 0.5) xRadius:6.5 yRadius:6.5];
    edge.lineWidth = 1.0;
    [dw_ink(0.11) set];
    [edge stroke];

    NSArray<NSString *> *labels = @[@"Auto", @"Light", @"Dark"];
    NSArray<NSString *> *vals = @[@"system", @"light", @"dark"];
    CGFloat segW = (b.size.width - 4.0) / 3.0;
    for (NSInteger i = 0; i < 3; i++) {
        BOOL active = [self.activeTheme isEqualToString:vals[(NSUInteger)i]];
        NSRect r = NSMakeRect(2.0 + i * segW, 2.0, segW, b.size.height - 4.0);
        if (active) {
            [dw_surface() set];
            [[NSBezierPath bezierPathWithRoundedRect:r xRadius:5.0 yRadius:5.0] fill];
            NSBezierPath *se = [NSBezierPath bezierPathWithRoundedRect:NSInsetRect(r, 0.5, 0.5) xRadius:4.5 yRadius:4.5];
            se.lineWidth = 1.0;
            [dw_ink(0.14) set];
            [se stroke];
        } else if (i == self.hoverIdx) {
            [dw_ink(0.05) set];
            [[NSBezierPath bezierPathWithRoundedRect:r xRadius:5.0 yRadius:5.0] fill];
        }
        NSDictionary *attrs = @{
            NSFontAttributeName: dw_ui(11.0),
            NSForegroundColorAttributeName: active ? dw_ink(0.96) : dw_ink(i == self.hoverIdx ? 0.78 : 0.52),
        };
        NSSize sz = [labels[(NSUInteger)i] sizeWithAttributes:attrs];
        [labels[(NSUInteger)i] drawAtPoint:NSMakePoint(round(NSMidX(r) - sz.width * 0.5),
                                                       round(NSMidY(r) - sz.height * 0.5))
                            withAttributes:attrs];
    }
}
@end

/* Root view that reacts live when macOS System Appearance flips Light <-> Dark */
@interface DWRootView : DWFlippedView
@property (nonatomic, copy) void (^onAppearanceChanged)(void);
@end
@implementation DWRootView
- (void)viewDidChangeEffectiveAppearance {
    [super viewDidChangeEffectiveAppearance];
    if (self.onAppearanceChanged) self.onAppearanceChanged();
}
@end

/* =========================================================================
 * Main Workbench Dashboard Window Controller
 * ========================================================================= */

@interface DWDashboardController : NSObject <NSWindowDelegate, NSTableViewDataSource, NSTableViewDelegate, NSTextFieldDelegate>
@property (nonatomic, assign) FFDashboardCallbacks cbs;
@property (nonatomic, strong) NSWindow *window;
@property (nonatomic, assign) int32_t currentTab;
@property (nonatomic, strong) NSDictionary *state;

/* Sidebar & window chrome controls */
@property (nonatomic, strong) DWRootView *rootView;
@property (nonatomic, strong) DWFlippedView *railView;
@property (nonatomic, strong) DWFlippedView *railHair;
@property (nonatomic, strong) DWFlippedView *footHair;
@property (nonatomic, strong) DWLogoView *logoView;
@property (nonatomic, strong) NSTextField *brandLabel;
@property (nonatomic, strong) NSArray<DWButton *> *navButtons;
@property (nonatomic, strong) DWThemeSegView *themeSeg;
@property (nonatomic, strong) DWFlippedView *sideStatusDot;
@property (nonatomic, strong) NSTextField *sideStatusLabel;
@property (nonatomic, strong) NSTextField *sideEngineLabel;
@property (nonatomic, strong) NSView *contentHost;

/* Persistent History search/filter state */
@property (nonatomic, copy) NSString *searchQuery;
@property (nonatomic, copy) NSString *appFilter;
@property (nonatomic, assign) int64_t selectedEntryId;

/* Live references inside History tab */
@property (nonatomic, strong) NSTextField *searchField;
@property (nonatomic, strong) DWDropdownButton *appDropdown;
@property (nonatomic, strong) NSTableView *historyTable;
@property (nonatomic, strong) NSTextField *detailTitleMeta;
@property (nonatomic, strong) NSTextField *detailTimingMeta;
@property (nonatomic, strong) NSTextField *detailRawBadge;
@property (nonatomic, strong) NSTextView *detailCleanedView;
@property (nonatomic, strong) NSTextView *detailRawView;
@property (nonatomic, strong) DWButton *detailCopyBtn;
@property (nonatomic, strong) DWButton *detailCopyRawBtn;
@property (nonatomic, strong) DWButton *detailDeleteBtn;
@property (nonatomic, strong) NSArray<NSDictionary *> *historyRows;

/* Live references inside Dictionary tab */
@property (nonatomic, strong) NSTextField *dictFromField;
@property (nonatomic, strong) NSTextField *dictToField;
@property (nonatomic, strong) NSTextField *snipTrigField;
@property (nonatomic, strong) NSTextField *snipExpField;
@end

static DWDashboardController *g_dash = nil;

@implementation DWDashboardController

- (instancetype)initWithCallbacks:(FFDashboardCallbacks)cbs {
    self = [super init];
    if (self) {
        _cbs = cbs;
        _currentTab = 0;
        _searchQuery = @"";
        _appFilter = @"";
        _selectedEntryId = -1;
        _historyRows = @[];
    }
    return self;
}

- (void)ensureWindow {
    if (self.window) return;

    NSRect frame = NSMakeRect(0, 0, 1040.0, 700.0);
    NSWindowStyleMask mask = NSWindowStyleMaskTitled
                           | NSWindowStyleMaskClosable
                           | NSWindowStyleMaskMiniaturizable
                           | NSWindowStyleMaskResizable
                           | NSWindowStyleMaskFullSizeContentView;
    NSWindow *w = [[NSWindow alloc] initWithContentRect:frame
                                              styleMask:mask
                                                backing:NSBackingStoreBuffered
                                                  defer:NO];
    w.title = @"Cadent";
    w.titleVisibility = NSWindowTitleHidden;
    w.titlebarAppearsTransparent = YES;
    w.backgroundColor = dw_canvas();
    w.minSize = NSMakeSize(900.0, 620.0);
    w.releasedWhenClosed = NO;
    w.delegate = self;
    [w center];

    w.appearance = [NSApp appearance];

    __weak typeof(self) weakSelf = self;
    DWRootView *root = [[DWRootView alloc] initWithFrame:frame];
    root.bgColor = dw_canvas();
    root.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    root.onAppearanceChanged = ^{
        [weakSelf refreshThemeAppearance];
    };
    w.contentView = root;
    self.rootView = root;

    /* Left Workbench Navigation Rail (196px) */
    CGFloat railW = 196.0;
    DWFlippedView *rail = [[DWFlippedView alloc] initWithFrame:NSMakeRect(0, 0, railW, frame.size.height)];
    rail.bgColor = dw_surface();
    rail.autoresizingMask = NSViewHeightSizable;
    [root addSubview:rail];
    self.railView = rail;

    DWFlippedView *railHair = [[DWFlippedView alloc] initWithFrame:NSMakeRect(railW - 1.0, 0, 1.0, frame.size.height)];
    railHair.bgColor = dw_ink(0.10);
    railHair.autoresizingMask = NSViewHeightSizable;
    [rail addSubview:railHair];
    self.railHair = railHair;

    /* Brand lockup below macOS traffic lights */
    DWLogoView *logo = [[DWLogoView alloc] initWithFrame:NSMakeRect(16.0, 40.0, 20.0, 20.0)];
    [rail addSubview:logo];
    self.logoView = logo;

    NSTextField *brand = [NSTextField labelWithString:@"Cadent"];
    brand.attributedStringValue = dw_tracked(@"Cadent", dw_display(15.5), dw_ink(0.96), -0.2);
    brand.frame = NSMakeRect(42.0, 39.0, 138.0, 22.0);
    [rail addSubview:brand];
    self.brandLabel = brand;

    /* Live status dot + status text */
    self.sideStatusDot = [[DWFlippedView alloc] initWithFrame:NSMakeRect(17.0, 72.0, 6.0, 6.0)];
    self.sideStatusDot.wantsLayer = YES;
    self.sideStatusDot.layer.cornerRadius = 3.0;
    self.sideStatusDot.layer.backgroundColor = [dw_green_hi(0.92) CGColor];
    [rail addSubview:self.sideStatusDot];

    self.sideStatusLabel = [NSTextField labelWithString:@"Ready · Fn"];
    self.sideStatusLabel.font = dw_num(11.5);
    self.sideStatusLabel.textColor = dw_ink(0.54);
    self.sideStatusLabel.lineBreakMode = NSLineBreakByTruncatingTail;
    self.sideStatusLabel.frame = NSMakeRect(29.0, 67.0, railW - 42.0, 15.0);
    [rail addSubview:self.sideStatusLabel];

    /* Navigation tabs */
    NSArray<NSString *> *tabTitles = @[@"Overview", @"History", @"Dictionary", @"Engine"];
    NSMutableArray<DWButton *> *btns = [NSMutableArray array];
    for (NSInteger i = 0; i < (NSInteger)tabTitles.count; i++) {
        DWButton *b = [[DWButton alloc] initWithFrame:NSMakeRect(10.0, 100.0 + i * 34.0, railW - 21.0, 30.0)
                                                label:tabTitles[(NSUInteger)i]
                                                style:DWBtnGhost];
        b.activeState = (i == self.currentTab);
        b.onClick = ^{ [weakSelf selectTab:(int32_t)i]; };
        [rail addSubview:b];
        [btns addObject:b];
    }
    self.navButtons = btns;

    /* Compact 1-click Auto / Light / Dark switcher above footer */
    self.themeSeg = [[DWThemeSegView alloc] initWithFrame:NSMakeRect(14.0, frame.size.height - 98.0, railW - 29.0, 26.0)];
    self.themeSeg.autoresizingMask = NSViewMinYMargin;
    self.themeSeg.onPick = ^(NSString *theme) {
        if (weakSelf.cbs.on_set_string) {
            weakSelf.cbs.on_set_string("theme", [theme UTF8String]);
        }
    };
    [rail addSubview:self.themeSeg];

    /* Bottom engine readout */
    DWFlippedView *footHair = [[DWFlippedView alloc] initWithFrame:NSMakeRect(14.0, frame.size.height - 62.0, railW - 28.0, 1.0)];
    footHair.bgColor = dw_ink(0.08);
    footHair.autoresizingMask = NSViewMinYMargin;
    [rail addSubview:footHair];
    self.footHair = footHair;

    self.sideEngineLabel = [NSTextField labelWithString:@"ASR  nemotron-ane\nLLM  Qwen2.5-1.5B"];
    self.sideEngineLabel.font = dw_num(11.0);
    self.sideEngineLabel.textColor = dw_ink(0.44);
    self.sideEngineLabel.maximumNumberOfLines = 2;
    self.sideEngineLabel.lineBreakMode = NSLineBreakByTruncatingTail;
    self.sideEngineLabel.frame = NSMakeRect(16.0, frame.size.height - 50.0, railW - 30.0, 34.0);
    self.sideEngineLabel.autoresizingMask = NSViewMinYMargin;
    [rail addSubview:self.sideEngineLabel];

    /* Main Content Host */
    self.contentHost = [[DWFlippedView alloc] initWithFrame:NSMakeRect(railW, 0, frame.size.width - railW, frame.size.height)];
    self.contentHost.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    [root addSubview:self.contentHost];

    /* Keyboard shortcuts scoped to key Workbench window: Cmd+1..4 tabs, Cmd+F search */
    [NSEvent addLocalMonitorForEventsMatchingMask:NSEventMaskKeyDown handler:^NSEvent * _Nullable(NSEvent *ev) {
        DWDashboardController *s = weakSelf;
        if (!s || !s.window || !s.window.isKeyWindow) return ev;
        NSEventModifierFlags flags = ev.modifierFlags & NSEventModifierFlagDeviceIndependentFlagsMask;
        if ((flags & NSEventModifierFlagCommand) && !(flags & (NSEventModifierFlagOption | NSEventModifierFlagControl))) {
            NSString *ch = ev.charactersIgnoringModifiers.lowercaseString;
            if ([ch isEqualToString:@"1"]) { [s selectTab:0]; return nil; }
            if ([ch isEqualToString:@"2"]) { [s selectTab:1]; return nil; }
            if ([ch isEqualToString:@"3"]) { [s selectTab:2]; return nil; }
            if ([ch isEqualToString:@"4"]) { [s selectTab:3]; return nil; }
            if ([ch isEqualToString:@"f"]) {
                if (s.currentTab != 1) [s selectTab:1];
                if (s.searchField) [s.window makeFirstResponder:s.searchField];
                return nil;
            }
        }
        return ev;
    }];

    self.window = w;
}

- (void)refreshThemeAppearance {
    if (!self.window) return;
    self.window.appearance = [NSApp appearance];
    self.window.backgroundColor = dw_canvas();
    self.rootView.bgColor = dw_canvas();
    self.railView.bgColor = dw_surface();
    self.railHair.bgColor = dw_ink(0.10);
    self.footHair.bgColor = dw_ink(0.08);
    self.brandLabel.attributedStringValue = dw_tracked(@"Cadent", dw_display(15.5), dw_ink(0.96), -0.2);
    self.sideStatusLabel.textColor = dw_ink(0.54);
    self.sideEngineLabel.textColor = dw_ink(0.44);
    [self syncSidebarFromState];
    [self.rootView setNeedsDisplay:YES];
    [self.railView setNeedsDisplay:YES];
    [self.railHair setNeedsDisplay:YES];
    [self.footHair setNeedsDisplay:YES];
    [self.logoView setNeedsDisplay:YES];
    [self.themeSeg setNeedsDisplay:YES];
    for (DWButton *b in self.navButtons) [b setNeedsDisplay:YES];
    [self rebuildActiveTab];
}

- (void)syncSidebarFromState {
    if (!self.window || !self.state) return;
    NSString *status = self.state[@"status_text"] ?: @"Ready";
    NSString *trig = self.state[@"trigger_label"] ?: @"Fn";
    self.sideStatusLabel.stringValue = [NSString stringWithFormat:@"%@ · %@", status, trig];
    BOOL active = ([status.lowercaseString containsString:@"listen"] || [status.lowercaseString containsString:@"transcrib"]);
    self.sideStatusDot.layer.backgroundColor = active ? [dw_accent(0.95) CGColor] : [dw_green_hi(0.90) CGColor];

    NSString *asr = self.state[@"asr_engine"] ?: @"none";
    BOOL llmOn = [self.state[@"llm_enabled"] boolValue];
    NSString *llm = llmOn ? dw_short_model(self.state[@"llm_model"]) : @"off";
    self.sideEngineLabel.stringValue = [NSString stringWithFormat:@"ASR  %@\nLLM  %@", asr, llm];

    NSString *theme = self.state[@"theme"] ?: @"system";
    if (self.themeSeg && ![self.themeSeg.activeTheme isEqualToString:theme]) {
        self.themeSeg.activeTheme = theme;
        [self.themeSeg setNeedsDisplay:YES];
    }
}

- (void)selectTab:(int32_t)tab {
    self.currentTab = tab;
    for (NSInteger i = 0; i < (NSInteger)self.navButtons.count; i++) {
        self.navButtons[(NSUInteger)i].activeState = (i == tab);
        [self.navButtons[(NSUInteger)i] setNeedsDisplay:YES];
    }
    [self rebuildActiveTab];
}

- (void)showWithTab:(int32_t)tab {
    [self ensureWindow];
    if (tab >= 0 && tab <= 3) {
        self.currentTab = tab;
    }
    for (NSInteger i = 0; i < (NSInteger)self.navButtons.count; i++) {
        self.navButtons[(NSUInteger)i].activeState = (i == self.currentTab);
        [self.navButtons[(NSUInteger)i] setNeedsDisplay:YES];
    }
    [self syncSidebarFromState];
    if (self.cbs.on_refresh) {
        self.cbs.on_refresh([self.searchQuery UTF8String], [self.appFilter UTF8String]);
    }
    [self rebuildActiveTab];
    [self.window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];
}

- (void)windowDidResize:(NSNotification *)notification {
    (void)notification;
    if (self.window.isVisible) {
        [self rebuildActiveTab];
    }
}

- (void)applyStateDict:(NSDictionary *)dict {
    self.state = dict;
    if (!self.window) return;
    [self syncSidebarFromState];

    if (!self.window.isVisible) return;

    if (self.currentTab == 1 && self.historyTable) {
        [self refreshHistoryDataOnly];
    } else if (self.currentTab != 2 || !self.window.firstResponder ||
               (self.window.firstResponder != self.dictFromField.currentEditor &&
                self.window.firstResponder != self.dictToField.currentEditor &&
                self.window.firstResponder != self.snipTrigField.currentEditor &&
                self.window.firstResponder != self.snipExpField.currentEditor)) {
        [self rebuildActiveTab];
    }
}

- (void)rebuildActiveTab {
    for (NSView *v in [self.contentHost.subviews copy]) {
        [v removeFromSuperview];
    }
    self.historyTable = nil;
    self.searchField = nil;
    self.appDropdown = nil;

    if (self.currentTab == 0) [self buildOverviewTab];
    else if (self.currentTab == 1) [self buildHistoryTab];
    else if (self.currentTab == 2) [self buildDictionaryTab];
    else [self buildEngineTab];
}

/* =========================================================================
 * TAB 0: OVERVIEW (Statistics, 14-day chart, latency breakdown, top apps)
 * ========================================================================= */

- (void)buildOverviewTab {
    CGFloat W = self.contentHost.bounds.size.width;
    CGFloat H = self.contentHost.bounds.size.height;

    NSScrollView *scroll = [[NSScrollView alloc] initWithFrame:NSMakeRect(0, 0, W, H)];
    scroll.hasVerticalScroller = YES;
    scroll.autohidesScrollers = YES;
    scroll.drawsBackground = NO;
    scroll.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;

    CGFloat pad = 26.0;
    CGFloat innerW = W - pad * 2.0;
    DWFlippedView *doc = [[DWFlippedView alloc] initWithFrame:NSMakeRect(0, 0, W, H)];

    NSDictionary *stats = self.state[@"stats"] ?: @{};
    long long sessions = [stats[@"sessions"] longLongValue];
    long long totalWords = [stats[@"total_words"] longLongValue];
    long long wordsToday = [stats[@"words_today"] longLongValue];
    long long words7d = [stats[@"words_7d"] longLongValue];
    double p50 = [stats[@"p50_latency_ms"] doubleValue];
    double p95 = [stats[@"p95_latency_ms"] doubleValue];
    double avgWpm = [stats[@"avg_wpm"] doubleValue];
    double timeSaved = [stats[@"time_saved_min"] doubleValue];
    long long streak = [stats[@"streak_days"] longLongValue];
    long long transforms = [stats[@"transforms"] longLongValue];
    double avgAsr = [stats[@"avg_asr_ms"] doubleValue];
    double avgLlm = [stats[@"avg_llm_ms"] doubleValue];
    double avgInj = [stats[@"avg_inject_ms"] doubleValue];

    /* Header aligned with sidebar brand */
    CGFloat y = 32.0;
    NSTextField *title = [NSTextField labelWithString:@"Overview"];
    title.attributedStringValue = dw_tracked(@"Overview", dw_display(22.0), dw_ink(0.96), -0.3);
    title.frame = NSMakeRect(pad, y, 220.0, 28.0);
    [doc addSubview:title];

    NSString *llmTag = [self.state[@"llm_enabled"] boolValue]
                         ? dw_short_model(self.state[@"llm_model"])
                         : @"LLM off";
    NSString *subText = [NSString stringWithFormat:@"100%% local · %@ · %@",
                         self.state[@"asr_engine"] ?: @"nemotron-ane", llmTag];
    NSTextField *sub = [NSTextField labelWithString:subText];
    sub.font = dw_num(11.5);
    sub.textColor = dw_ink(0.46);
    sub.alignment = NSTextAlignmentRight;
    sub.lineBreakMode = NSLineBreakByTruncatingTail;
    sub.frame = NSMakeRect(pad + 220.0, y + 7.0, innerW - 220.0, 16.0);
    [doc addSubview:sub];
    y += 42.0;

    /* 4 KPI Cards */
    CGFloat gap = 12.0;
    CGFloat cardW = floor((innerW - gap * 3.0) / 4.0);
    CGFloat cardH = 82.0;

    NSString *savedSub = (timeSaved >= 10.0)
        ? [NSString stringWithFormat:@"%.0f min saved", timeSaved]
        : [NSString stringWithFormat:@"%.1f min saved", timeSaved];
    NSString *dictSub = (transforms > 0)
        ? [NSString stringWithFormat:@"%lldd streak · %lld edits", streak, transforms]
        : [NSString stringWithFormat:@"%lld day streak", streak];

    NSArray *kpis = @[
        @[@"Words dictated", dw_fmt_int(totalWords),
          [NSString stringWithFormat:@"%@ today · %@ 7d", dw_fmt_int(wordsToday), dw_fmt_int(words7d)],
          dw_ink(0.50)],
        @[@"Speaking speed",
          avgWpm > 1.0 ? [NSString stringWithFormat:@"%.0f wpm", avgWpm] : @"—",
          savedSub,
          dw_green_hi(0.92)],
        @[@"Key-up latency",
          sessions > 0 ? [NSString stringWithFormat:@"%.0f ms", p50] : @"—",
          sessions > 0 ? [NSString stringWithFormat:@"p50 · %.0f ms p95", p95] : @"No samples yet",
          dw_ink(0.50)],
        @[@"Dictations", dw_fmt_int(sessions), dictSub, dw_ink(0.50)],
    ];

    for (NSInteger i = 0; i < 4; i++) {
        NSArray *k = kpis[(NSUInteger)i];
        CGFloat x = pad + i * (cardW + gap);
        CGFloat w = (i == 3) ? (pad + innerW - x) : cardW;
        DWCardView *card = [[DWCardView alloc] initWithFrame:NSMakeRect(x, y, w, cardH)];
        NSTextField *lbl = [NSTextField labelWithString:k[0]];
        lbl.font = dw_ui(11.5);
        lbl.textColor = dw_ink(0.52);
        lbl.frame = NSMakeRect(14.0, 11.0, w - 28.0, 15.0);
        [card addSubview:lbl];

        NSTextField *val = [NSTextField labelWithString:k[1]];
        val.attributedStringValue = dw_tracked(k[1], dw_num(22.0), dw_ink(0.96), -0.4);
        val.frame = NSMakeRect(14.0, 30.0, w - 28.0, 26.0);
        [card addSubview:val];

        NSTextField *meta = [NSTextField labelWithString:k[2]];
        meta.font = dw_num(11.0);
        meta.textColor = k[3];
        meta.lineBreakMode = NSLineBreakByTruncatingTail;
        meta.frame = NSMakeRect(14.0, 60.0, w - 28.0, 14.0);
        [card addSubview:meta];

        [doc addSubview:card];
    }
    y += cardH + 14.0;

    /* 14-Day Activity Chart Card */
    CGFloat chartCardH = 148.0;
    DWCardView *chartCard = [[DWCardView alloc] initWithFrame:NSMakeRect(pad, y, innerW, chartCardH)];
    NSTextField *chTitle = [NSTextField labelWithString:@"Daily words (14 days)"];
    chTitle.font = dw_ui(12.5);
    chTitle.textColor = dw_ink(0.88);
    chTitle.frame = NSMakeRect(16.0, 12.0, 220.0, 16.0);
    [chartCard addSubview:chTitle];

    NSArray<NSDictionary *> *daily = stats[@"daily"] ?: @[];
    long long maxDay = 0;
    for (NSDictionary *d in daily) {
        long long ww = [d[@"words"] longLongValue];
        if (ww > maxDay) maxDay = ww;
    }
    NSString *defaultPeak = [NSString stringWithFormat:@"Peak %@ words/day", dw_fmt_int(maxDay)];
    NSTextField *chReadout = [NSTextField labelWithString:defaultPeak];
    chReadout.font = dw_num(11.0);
    chReadout.textColor = dw_ink(0.46);
    chReadout.alignment = NSTextAlignmentRight;
    chReadout.frame = NSMakeRect(innerW - 300.0, 12.0, 284.0, 16.0);
    [chartCard addSubview:chReadout];

    DWActivityChartView *chart = [[DWActivityChartView alloc] initWithFrame:NSMakeRect(14.0, 34.0, innerW - 28.0, chartCardH - 42.0)];
    chart.daily = daily;
    __weak NSTextField *weakReadout = chReadout;
    chart.onHoverText = ^(NSString *txt) {
        weakReadout.stringValue = txt ?: defaultPeak;
        weakReadout.textColor = txt ? dw_ink(0.88) : dw_ink(0.46);
    };
    [chartCard addSubview:chart];
    [doc addSubview:chartCard];
    y += chartCardH + 14.0;

    /* Latency Breakdown Card */
    CGFloat latCardH = 68.0;
    DWCardView *latCard = [[DWCardView alloc] initWithFrame:NSMakeRect(pad, y, innerW, latCardH)];
    NSTextField *latTitle = [NSTextField labelWithString:@"Average pipeline breakdown"];
    latTitle.font = dw_ui(12.5);
    latTitle.textColor = dw_ink(0.88);
    latTitle.frame = NSMakeRect(16.0, 11.0, 240.0, 16.0);
    [latCard addSubview:latTitle];

    NSString *llmPctStr = [NSString stringWithFormat:@"LLM ran on %.0f%% of dictations", [stats[@"llm_used_pct"] doubleValue]];
    NSTextField *llmPct = [NSTextField labelWithString:llmPctStr];
    llmPct.font = dw_num(11.0);
    llmPct.textColor = dw_ink(0.46);
    llmPct.alignment = NSTextAlignmentRight;
    llmPct.frame = NSMakeRect(innerW - 260.0, 11.0, 244.0, 16.0);
    [latCard addSubview:llmPct];

    DWLatencyBarView *latBar = [[DWLatencyBarView alloc] initWithFrame:NSMakeRect(16.0, 34.0, innerW - 32.0, 25.0)];
    latBar.asrMs = avgAsr;
    latBar.llmMs = avgLlm;
    latBar.injectMs = avgInj;
    [latCard addSubview:latBar];
    [doc addSubview:latCard];
    y += latCardH + 14.0;

    /* Two-column lower row: Top Apps + Recent Dictations (fits above the fold at 680px!) */
    CGFloat colGap = 14.0;
    CGFloat leftW = floor(innerW * 0.42);
    CGFloat rightW = innerW - leftW - colGap;
    CGFloat lowerH = fmax(210.0, H - y - 24.0);

    DWCardView *appsCard = [[DWCardView alloc] initWithFrame:NSMakeRect(pad, y, leftW, lowerH)];
    NSTextField *aHdr = [NSTextField labelWithString:@"Top apps"];
    aHdr.font = dw_ui(12.5);
    aHdr.textColor = dw_ink(0.88);
    aHdr.frame = NSMakeRect(16.0, 13.0, 160.0, 16.0);
    [appsCard addSubview:aHdr];

    NSArray<NSDictionary *> *topApps = stats[@"top_apps"] ?: @[];
    if (topApps.count == 0) {
        NSTextField *empty = [NSTextField labelWithString:@"Dictate in any app to see per-app stats."];
        empty.font = dw_ui(12.0);
        empty.textColor = dw_ink(0.44);
        empty.frame = NSMakeRect(16.0, 44.0, leftW - 32.0, 20.0);
        [appsCard addSubview:empty];
    } else {
        NSInteger nApps = (NSInteger)MIN(topApps.count, 5);
        CGFloat ry = 40.0;
        for (NSInteger i = 0; i < nApps; i++) {
            NSDictionary *ap = topApps[(NSUInteger)i];
            NSTextField *an = [NSTextField labelWithString:(ap[@"app"] ?: @"Unknown")];
            an.font = dw_ui(12.5);
            an.textColor = dw_ink(0.88);
            an.lineBreakMode = NSLineBreakByTruncatingTail;
            an.frame = NSMakeRect(16.0, ry, leftW - 142.0, 17.0);
            [appsCard addSubview:an];

            NSString *av = [NSString stringWithFormat:@"%@ w · %.0f ms",
                            dw_fmt_int([ap[@"words"] longLongValue]), [ap[@"avg_ms"] doubleValue]];
            NSTextField *am = [NSTextField labelWithString:av];
            am.font = dw_num(11.0);
            am.textColor = dw_ink(0.50);
            am.alignment = NSTextAlignmentRight;
            am.frame = NSMakeRect(leftW - 134.0, ry + 1.0, 118.0, 15.0);
            [appsCard addSubview:am];

            if (i < nApps - 1) {
                DWFlippedView *hr = [[DWFlippedView alloc] initWithFrame:NSMakeRect(16.0, ry + 25.0, leftW - 32.0, 1.0)];
                hr.bgColor = dw_ink(0.06);
                [appsCard addSubview:hr];
            }
            ry += 32.0;
        }
    }
    [doc addSubview:appsCard];

    DWCardView *recCard = [[DWCardView alloc] initWithFrame:NSMakeRect(pad + leftW + colGap, y, rightW, lowerH)];
    NSTextField *rHdr = [NSTextField labelWithString:@"Recent dictations"];
    rHdr.font = dw_ui(12.5);
    rHdr.textColor = dw_ink(0.88);
    rHdr.frame = NSMakeRect(16.0, 13.0, 180.0, 16.0);
    [recCard addSubview:rHdr];

    __weak typeof(self) weakSelf = self;
    DWButton *allBtn = [[DWButton alloc] initWithFrame:NSMakeRect(rightW - 84.0, 9.0, 70.0, 24.0)
                                                 label:@"View all"
                                                 style:DWBtnSecondary];
    allBtn.onClick = ^{ [weakSelf selectTab:1]; };
    [recCard addSubview:allBtn];

    NSArray<NSDictionary *> *hist = self.state[@"history"] ?: @[];
    if (hist.count == 0) {
        NSTextField *empty = [NSTextField labelWithString:@"Hold your trigger key and speak to create your first entry."];
        empty.font = dw_ui(12.0);
        empty.textColor = dw_ink(0.44);
        empty.frame = NSMakeRect(16.0, 44.0, rightW - 32.0, 32.0);
        [recCard addSubview:empty];
    } else {
        NSInteger nRec = (NSInteger)MIN(hist.count, 3);
        CGFloat ry = 42.0;
        for (NSInteger i = 0; i < nRec; i++) {
            NSDictionary *item = hist[(NSUInteger)i];
            NSTextField *txt = [NSTextField labelWithString:(item[@"final_text"] ?: @"")];
            txt.font = dw_ui(12.5);
            txt.textColor = dw_ink(0.90);
            txt.lineBreakMode = NSLineBreakByTruncatingTail;
            txt.frame = NSMakeRect(16.0, ry, rightW - 32.0, 17.0);
            [recCard addSubview:txt];

            NSString *m = [NSString stringWithFormat:@"%@ · %@ · %lld w · %.0f ms",
                           dw_fmt_ts(item[@"ts"]), item[@"app"] ?: @"",
                           [item[@"words"] longLongValue], [item[@"total_ms"] doubleValue]];
            NSTextField *ml = [NSTextField labelWithString:m];
            ml.font = dw_num(11.0);
            ml.textColor = dw_ink(0.45);
            ml.lineBreakMode = NSLineBreakByTruncatingTail;
            ml.frame = NSMakeRect(16.0, ry + 19.0, rightW - 32.0, 14.0);
            [recCard addSubview:ml];

            if (i < nRec - 1) {
                DWFlippedView *hr = [[DWFlippedView alloc] initWithFrame:NSMakeRect(16.0, ry + 42.0, rightW - 32.0, 1.0)];
                hr.bgColor = dw_ink(0.06);
                [recCard addSubview:hr];
            }
            ry += 53.0;
        }
    }
    [doc addSubview:recCard];
    y += lowerH + 24.0;

    doc.frame = NSMakeRect(0, 0, W, fmax(H, y));
    scroll.documentView = doc;
    [self.contentHost addSubview:scroll];
}

/* =========================================================================
 * TAB 1: HISTORY (Searchable split master-detail + Raw vs Cleaned diff)
 * ========================================================================= */

- (void)buildHistoryTab {
    CGFloat W = self.contentHost.bounds.size.width;
    CGFloat H = self.contentHost.bounds.size.height;
    CGFloat pad = 26.0;

    NSTextField *title = [NSTextField labelWithString:@"History"];
    title.attributedStringValue = dw_tracked(@"History", dw_display(22.0), dw_ink(0.96), -0.3);
    title.frame = NSMakeRect(pad, 32.0, 160.0, 28.0);
    [self.contentHost addSubview:title];

    /* Top toolbar: Padded Search + Flat Workbench App Filter + Export + Clear */
    CGFloat barY = 70.0;
    CGFloat rightGroupW = 132.0 + 8.0 + 92.0 + 8.0 + 76.0;
    self.searchField = dw_make_input(NSMakeRect(pad, barY, W - pad * 2.0 - rightGroupW - 10.0, 28.0), @"Search transcripts or apps");
    self.searchField.stringValue = self.searchQuery ?: @"";
    self.searchField.delegate = self;
    [self.contentHost addSubview:self.searchField];

    __weak typeof(self) weakSelf = self;
    self.appDropdown = [[DWDropdownButton alloc] initWithFrame:NSMakeRect(W - pad - rightGroupW, barY, 132.0, 28.0)];
    self.appDropdown.onSelect = ^(NSInteger idx, NSString *selTitle) {
        weakSelf.appFilter = (idx <= 0) ? @"" : (selTitle ?: @"");
        if (weakSelf.cbs.on_refresh) {
            weakSelf.cbs.on_refresh([weakSelf.searchQuery UTF8String], [weakSelf.appFilter UTF8String]);
        }
    };
    [self.contentHost addSubview:self.appDropdown];

    DWButton *expBtn = [[DWButton alloc] initWithFrame:NSMakeRect(W - pad - 176.0, barY, 92.0, 28.0)
                                                 label:@"Export JSON"
                                                 style:DWBtnSecondary];
    expBtn.onClick = ^{
        if (weakSelf.cbs.on_export_history) weakSelf.cbs.on_export_history();
    };
    [self.contentHost addSubview:expBtn];

    DWButton *clrBtn = [[DWButton alloc] initWithFrame:NSMakeRect(W - pad - 76.0, barY, 76.0, 28.0)
                                                 label:@"Clear all"
                                                 style:DWBtnDangerQuiet];
    clrBtn.onClick = ^{
        NSAlert *a = [[NSAlert alloc] init];
        a.messageText = @"Clear all dictation history";
        a.informativeText = @"This permanently removes all saved transcripts and statistics.";
        [a addButtonWithTitle:@"Clear"];
        [a addButtonWithTitle:@"Cancel"];
        a.alertStyle = NSAlertStyleWarning;
        if ([a runModal] == NSAlertFirstButtonReturn) {
            if (weakSelf.cbs.on_clear_history) weakSelf.cbs.on_clear_history();
        }
    };
    [self.contentHost addSubview:clrBtn];

    /* 1px horizontal divider */
    DWFlippedView *topHair = [[DWFlippedView alloc] initWithFrame:NSMakeRect(0, 110.0, W, 1.0)];
    topHair.bgColor = dw_ink(0.10);
    [self.contentHost addSubview:topHair];

    /* Master-detail split */
    CGFloat bodyY = 111.0;
    CGFloat bodyH = H - bodyY;
    CGFloat listW = floor(W * 0.44);

    NSScrollView *listScroll = [[NSScrollView alloc] initWithFrame:NSMakeRect(0, bodyY, listW, bodyH)];
    listScroll.hasVerticalScroller = YES;
    listScroll.autohidesScrollers = YES;
    listScroll.drawsBackground = NO;

    NSTableView *tv = [[NSTableView alloc] initWithFrame:NSMakeRect(0, 0, listW, bodyH)];
    tv.backgroundColor = [NSColor clearColor];
    tv.headerView = nil;
    tv.rowHeight = 58.0;
    tv.intercellSpacing = NSMakeSize(0, 0);
    tv.selectionHighlightStyle = NSTableViewSelectionHighlightStyleNone;
    tv.dataSource = self;
    tv.delegate = self;
    NSTableColumn *col = [[NSTableColumn alloc] initWithIdentifier:@"main"];
    col.width = listW;
    [tv addTableColumn:col];
    listScroll.documentView = tv;
    [self.contentHost addSubview:listScroll];
    self.historyTable = tv;

    /* 1px vertical split hairline */
    DWFlippedView *midHair = [[DWFlippedView alloc] initWithFrame:NSMakeRect(listW, bodyY, 1.0, bodyH)];
    midHair.bgColor = dw_ink(0.10);
    [self.contentHost addSubview:midHair];

    /* Detail inspector pane */
    CGFloat detX = listW + 22.0;
    CGFloat detW = W - detX - 24.0;
    DWFlippedView *det = [[DWFlippedView alloc] initWithFrame:NSMakeRect(detX, bodyY + 18.0, detW, bodyH - 36.0)];

    self.detailTitleMeta = [NSTextField labelWithString:@"Select a dictation to inspect."];
    self.detailTitleMeta.font = dw_ui(12.5);
    self.detailTitleMeta.textColor = dw_ink(0.86);
    self.detailTitleMeta.lineBreakMode = NSLineBreakByTruncatingTail;
    self.detailTitleMeta.frame = NSMakeRect(0, 0, detW, 17.0);
    [det addSubview:self.detailTitleMeta];

    self.detailTimingMeta = [NSTextField labelWithString:@""];
    self.detailTimingMeta.font = dw_num(11.0);
    self.detailTimingMeta.textColor = dw_ink(0.46);
    self.detailTimingMeta.lineBreakMode = NSLineBreakByTruncatingTail;
    self.detailTimingMeta.frame = NSMakeRect(0, 20.0, detW, 15.0);
    [det addSubview:self.detailTimingMeta];

    NSTextField *cLbl = [NSTextField labelWithString:@"Final text"];
    cLbl.font = dw_ui(11.5);
    cLbl.textColor = dw_ink(0.50);
    cLbl.frame = NSMakeRect(0, 46.0, 140.0, 15.0);
    [det addSubview:cLbl];

    CGFloat cardsAvail = fmax(180.0, det.bounds.size.height - 144.0);
    CGFloat cCardH = floor(cardsAvail * 0.56);
    CGFloat rCardH = cardsAvail - cCardH;

    DWCardView *cCard = [[DWCardView alloc] initWithFrame:NSMakeRect(0, 65.0, detW, cCardH)];
    NSTextView *cTv = nil;
    NSScrollView *cSv = dw_make_text_box(NSMakeRect(2.0, 2.0, detW - 4.0, cCardH - 4.0), dw_ui(13.5), dw_ink(0.95), &cTv);
    self.detailCleanedView = cTv;
    [cCard addSubview:cSv];
    [det addSubview:cCard];

    CGFloat rawTop = NSMaxY(cCard.frame) + 14.0;
    NSTextField *rLbl = [NSTextField labelWithString:@"Raw speech transcript"];
    rLbl.font = dw_ui(11.5);
    rLbl.textColor = dw_ink(0.50);
    rLbl.frame = NSMakeRect(0, rawTop, 180.0, 15.0);
    [det addSubview:rLbl];

    self.detailRawBadge = [NSTextField labelWithString:@""];
    self.detailRawBadge.font = dw_num(11.0);
    self.detailRawBadge.textColor = dw_ink(0.40);
    self.detailRawBadge.alignment = NSTextAlignmentRight;
    self.detailRawBadge.frame = NSMakeRect(detW - 180.0, rawTop, 180.0, 15.0);
    [det addSubview:self.detailRawBadge];

    DWCardView *rCard = [[DWCardView alloc] initWithFrame:NSMakeRect(0, rawTop + 19.0, detW, rCardH)];
    rCard.fillColor = dw_input_bg();
    NSTextView *rTv = nil;
    NSScrollView *rSv = dw_make_text_box(NSMakeRect(2.0, 2.0, detW - 4.0, rCardH - 4.0), dw_ui(12.5), dw_ink(0.68), &rTv);
    self.detailRawView = rTv;
    [rCard addSubview:rSv];
    [det addSubview:rCard];

    CGFloat actY = det.bounds.size.height - 28.0;
    self.detailCopyBtn = [[DWButton alloc] initWithFrame:NSMakeRect(0, actY, 80.0, 28.0) label:@"Copy" style:DWBtnPrimary];
    self.detailCopyBtn.onClick = ^{
        NSString *t = weakSelf.detailCleanedView.string;
        if (t.length > 0 && weakSelf.cbs.on_copy_text) weakSelf.cbs.on_copy_text([t UTF8String]);
    };
    [det addSubview:self.detailCopyBtn];

    self.detailCopyRawBtn = [[DWButton alloc] initWithFrame:NSMakeRect(88.0, actY, 88.0, 28.0) label:@"Copy raw" style:DWBtnSecondary];
    self.detailCopyRawBtn.onClick = ^{
        NSString *t = weakSelf.detailRawView.string;
        if (t.length > 0 && weakSelf.cbs.on_copy_text) weakSelf.cbs.on_copy_text([t UTF8String]);
    };
    [det addSubview:self.detailCopyRawBtn];

    self.detailDeleteBtn = [[DWButton alloc] initWithFrame:NSMakeRect(detW - 72.0, actY, 72.0, 28.0) label:@"Delete" style:DWBtnDangerQuiet];
    self.detailDeleteBtn.onClick = ^{
        if (weakSelf.selectedEntryId > 0 && weakSelf.cbs.on_delete_entry) {
            weakSelf.cbs.on_delete_entry(weakSelf.selectedEntryId);
        }
    };
    [det addSubview:self.detailDeleteBtn];

    [self.contentHost addSubview:det];
    [self refreshHistoryDataOnly];
}

- (void)refreshHistoryDataOnly {
    self.historyRows = self.state[@"history"] ?: @[];

    if (self.appDropdown) {
        NSMutableArray<NSString *> *opts = [NSMutableArray arrayWithObject:@"All apps"];
        NSArray<NSDictionary *> *apps = self.state[@"stats"][@"top_apps"] ?: @[];
        for (NSDictionary *a in apps) {
            NSString *name = a[@"app"];
            if (name.length > 0 && ![name isEqualToString:@"Unknown"] && ![opts containsObject:name]) {
                [opts addObject:name];
            }
        }
        if (self.appFilter.length > 0 && ![opts containsObject:self.appFilter]) {
            [opts addObject:self.appFilter];
        }
        self.appDropdown.items = opts;
        NSInteger idx = (self.appFilter.length > 0) ? (NSInteger)[opts indexOfObject:self.appFilter] : 0;
        self.appDropdown.selectedIndex = (idx == NSNotFound) ? 0 : idx;
        [self.appDropdown setNeedsDisplay:YES];
    }

    [self.historyTable reloadData];

    NSInteger selRow = -1;
    if (self.historyRows.count > 0) {
        for (NSInteger i = 0; i < (NSInteger)self.historyRows.count; i++) {
            if ([self.historyRows[(NSUInteger)i][@"id"] longLongValue] == self.selectedEntryId) {
                selRow = i;
                break;
            }
        }
        if (selRow < 0) selRow = 0;
        [self.historyTable selectRowIndexes:[NSIndexSet indexSetWithIndex:(NSUInteger)selRow] byExtendingSelection:NO];
        [self updateDetailForRow:selRow];
    } else {
        self.selectedEntryId = -1;
        self.detailTitleMeta.stringValue = @"No matching dictations.";
        self.detailTimingMeta.stringValue = @"";
        self.detailRawBadge.stringValue = @"";
        self.detailCleanedView.string = @"";
        self.detailRawView.string = @"";
        self.detailCopyBtn.enabled = NO;
        self.detailCopyRawBtn.enabled = NO;
        self.detailDeleteBtn.enabled = NO;
    }
}

- (void)updateDetailForRow:(NSInteger)row {
    if (row < 0 || row >= (NSInteger)self.historyRows.count) return;
    NSDictionary *item = self.historyRows[(NSUInteger)row];
    self.selectedEntryId = [item[@"id"] longLongValue];

    NSString *mode = item[@"mode"] ?: @"dictation";
    NSString *tag = [mode isEqualToString:@"transform"] ? @" · edit by voice" : @"";
    self.detailTitleMeta.stringValue = [NSString stringWithFormat:@"%@ · %@%@ · %lld words · %.0f wpm",
                                        dw_fmt_ts(item[@"ts"]),
                                        item[@"app"] ?: @"",
                                        tag,
                                        [item[@"words"] longLongValue],
                                        [item[@"wpm"] doubleValue]];
    self.detailTimingMeta.stringValue = [NSString stringWithFormat:@"%.0fms total · %.0fms asr · %.0fms llm · %.1fms ins",
                                         [item[@"total_ms"] doubleValue],
                                         [item[@"asr_ms"] doubleValue],
                                         [item[@"llm_ms"] doubleValue],
                                         [item[@"inject_ms"] doubleValue]];

    NSString *fin = item[@"final_text"] ?: @"";
    NSString *raw = item[@"raw"] ?: @"";
    self.detailCleanedView.string = fin;
    self.detailRawView.string = raw;
    self.detailRawBadge.stringValue = [fin isEqualToString:raw] ? @"Unchanged (fast path)" : @"Edited by LLM";

    self.detailCopyBtn.enabled = YES;
    self.detailCopyRawBtn.enabled = YES;
    self.detailDeleteBtn.enabled = YES;
    [self.detailCopyBtn setNeedsDisplay:YES];
    [self.detailCopyRawBtn setNeedsDisplay:YES];
    [self.detailDeleteBtn setNeedsDisplay:YES];
}

- (void)controlTextDidChange:(NSNotification *)obj {
    if (obj.object == self.searchField) {
        self.searchQuery = self.searchField.stringValue ?: @"";
        if (self.cbs.on_refresh) {
            self.cbs.on_refresh([self.searchQuery UTF8String], [self.appFilter UTF8String]);
        }
    }
}

- (BOOL)control:(NSControl *)control textView:(NSTextView *)textView doCommandBySelector:(SEL)commandSelector {
    (void)textView;
    if (commandSelector == @selector(insertNewline:)) {
        if (control == self.dictFromField || control == self.dictToField) {
            [self submitDictionaryEntry];
            return YES;
        }
        if (control == self.snipTrigField || control == self.snipExpField) {
            [self submitSnippetEntry];
            return YES;
        }
    }
    return NO;
}

- (NSInteger)numberOfRowsInTableView:(NSTableView *)tv {
    (void)tv;
    return (NSInteger)self.historyRows.count;
}

- (NSView *)tableView:(NSTableView *)tv viewForTableColumn:(NSTableColumn *)col row:(NSInteger)row {
    (void)col;
    DWHistoryRowCell *cell = [tv makeViewWithIdentifier:@"histRow" owner:self];
    if (!cell) {
        cell = [[DWHistoryRowCell alloc] initWithFrame:NSMakeRect(0, 0, tv.bounds.size.width, 58.0)];
        cell.identifier = @"histRow";
    }
    NSDictionary *item = self.historyRows[(NSUInteger)row];
    cell.previewLabel.stringValue = item[@"final_text"] ?: @"";
    NSString *mode = [item[@"mode"] isEqualToString:@"transform"] ? @" · edit" : @"";
    cell.metaLabel.stringValue = [NSString stringWithFormat:@"%@ · %@ · %lldw%@",
                                  dw_fmt_ts(item[@"ts"]), item[@"app"] ?: @"",
                                  [item[@"words"] longLongValue], mode];
    cell.latLabel.stringValue = [NSString stringWithFormat:@"%.0f ms", [item[@"total_ms"] doubleValue]];
    cell.rowSelected = ([item[@"id"] longLongValue] == self.selectedEntryId);
    cell.isLastRow = (row == (NSInteger)self.historyRows.count - 1);
    [cell setNeedsDisplay:YES];
    return cell;
}

- (void)tableViewSelectionDidChange:(NSNotification *)notification {
    (void)notification;
    NSInteger row = self.historyTable.selectedRow;
    if (row >= 0) {
        [self updateDetailForRow:row];
        [self.historyTable reloadData];
    }
}

/* =========================================================================
 * TAB 2: DICTIONARY & SNIPPETS (Live CRUD -> Aho-Corasick + Hotword Trie)
 * ========================================================================= */

- (void)submitDictionaryEntry {
    NSString *f = [self.dictFromField.stringValue stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
    NSString *t = [self.dictToField.stringValue stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
    if (f.length > 0 && t.length > 0 && self.cbs.on_add_dict) {
        self.dictFromField.stringValue = @"";
        self.dictToField.stringValue = @"";
        self.cbs.on_add_dict([f UTF8String], [t UTF8String]);
    }
}

- (void)submitSnippetEntry {
    NSString *k = [self.snipTrigField.stringValue stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
    NSString *v = [self.snipExpField.stringValue stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
    if (k.length > 0 && v.length > 0 && self.cbs.on_add_snippet) {
        self.snipTrigField.stringValue = @"";
        self.snipExpField.stringValue = @"";
        self.cbs.on_add_snippet([k UTF8String], [v UTF8String]);
    }
}

- (void)buildDictionaryTab {
    CGFloat W = self.contentHost.bounds.size.width;
    CGFloat H = self.contentHost.bounds.size.height;
    CGFloat pad = 26.0;
    CGFloat innerW = W - pad * 2.0;

    NSScrollView *scroll = [[NSScrollView alloc] initWithFrame:NSMakeRect(0, 0, W, H)];
    scroll.hasVerticalScroller = YES;
    scroll.autohidesScrollers = YES;
    scroll.drawsBackground = NO;
    scroll.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;

    DWFlippedView *doc = [[DWFlippedView alloc] initWithFrame:NSMakeRect(0, 0, W, H)];
    CGFloat y = 32.0;
    __weak typeof(self) weakSelf = self;

    NSTextField *title = [NSTextField labelWithString:@"Dictionary and snippets"];
    title.attributedStringValue = dw_tracked(@"Dictionary and snippets", dw_display(22.0), dw_ink(0.96), -0.3);
    title.frame = NSMakeRect(pad, y, 400.0, 28.0);
    [doc addSubview:title];
    y += 42.0;

    /* Section 1: Custom spellings */
    NSArray<NSDictionary *> *dictList = self.state[@"dictionary"] ?: @[];
    CGFloat dictCardH = 104.0 + (CGFloat)MAX((NSUInteger)1, dictList.count) * 38.0;
    DWCardView *dictCard = [[DWCardView alloc] initWithFrame:NSMakeRect(pad, y, innerW, dictCardH)];

    NSTextField *dHdr = [NSTextField labelWithString:@"Custom spellings"];
    dHdr.font = dw_ui(13.0);
    dHdr.textColor = dw_ink(0.92);
    dHdr.frame = NSMakeRect(16.0, 14.0, 220.0, 17.0);
    [dictCard addSubview:dHdr];

    NSTextField *dSub = [NSTextField labelWithString:@"Applied in CoreML hotword biasing, fast replacement, and LLM prompt."];
    dSub.font = dw_ui(11.5);
    dSub.textColor = dw_ink(0.48);
    dSub.frame = NSMakeRect(16.0, 33.0, innerW - 32.0, 15.0);
    [dictCard addSubview:dSub];

    CGFloat halfW = floor((innerW - 134.0) * 0.5);
    self.dictFromField = dw_make_input(NSMakeRect(16.0, 58.0, halfW, 30.0), @"Spoken (e.g. cadence)");
    self.dictToField = dw_make_input(NSMakeRect(16.0 + halfW + 24.0, 58.0, halfW, 30.0), @"Exact spelling (e.g. Cadent)");
    self.dictFromField.delegate = self;
    self.dictToField.delegate = self;
    [dictCard addSubview:self.dictFromField];
    [dictCard addSubview:self.dictToField];

    NSTextField *arr1 = [NSTextField labelWithString:@"→"];
    arr1.font = dw_ui(12.5);
    arr1.textColor = dw_ink(0.42);
    arr1.alignment = NSTextAlignmentCenter;
    arr1.frame = NSMakeRect(16.0 + halfW + 2.0, 65.0, 20.0, 16.0);
    [dictCard addSubview:arr1];

    DWButton *addDictBtn = [[DWButton alloc] initWithFrame:NSMakeRect(innerW - 82.0, 58.0, 66.0, 30.0) label:@"Add" style:DWBtnSecondary];
    addDictBtn.onClick = ^{ [weakSelf submitDictionaryEntry]; };
    [dictCard addSubview:addDictBtn];

    CGFloat ry = 100.0;
    if (dictList.count == 0) {
        NSTextField *e = [NSTextField labelWithString:@"No custom spellings configured."];
        e.font = dw_ui(12.0);
        e.textColor = dw_ink(0.42);
        e.frame = NSMakeRect(16.0, ry + 8.0, 280.0, 16.0);
        [dictCard addSubview:e];
    } else {
        for (NSDictionary *ent in dictList) {
            NSString *f = ent[@"from"] ?: @"";
            NSString *t = ent[@"to"] ?: @"";
            DWFlippedView *hr = [[DWFlippedView alloc] initWithFrame:NSMakeRect(16.0, ry, innerW - 32.0, 1.0)];
            hr.bgColor = dw_ink(0.07);
            [dictCard addSubview:hr];

            NSTextField *rowLbl = [NSTextField labelWithString:[NSString stringWithFormat:@"%@  →  %@", f, t]];
            rowLbl.font = dw_ui(12.5);
            rowLbl.textColor = dw_ink(0.86);
            rowLbl.lineBreakMode = NSLineBreakByTruncatingTail;
            rowLbl.frame = NSMakeRect(16.0, ry + 11.0, innerW - 110.0, 16.0);
            [dictCard addSubview:rowLbl];

            DWButton *rm = [[DWButton alloc] initWithFrame:NSMakeRect(innerW - 82.0, ry + 7.0, 66.0, 24.0) label:@"Remove" style:DWBtnDangerQuiet];
            rm.onClick = ^{
                if (weakSelf.cbs.on_remove_dict) weakSelf.cbs.on_remove_dict([f UTF8String]);
            };
            [dictCard addSubview:rm];
            ry += 38.0;
        }
    }
    [doc addSubview:dictCard];
    y += dictCardH + 16.0;

    /* Section 2: Voice Snippets */
    NSArray<NSDictionary *> *snipList = self.state[@"snippets"] ?: @[];
    CGFloat snipCardH = 104.0 + (CGFloat)MAX((NSUInteger)1, snipList.count) * 38.0;
    DWCardView *snipCard = [[DWCardView alloc] initWithFrame:NSMakeRect(pad, y, innerW, snipCardH)];

    NSTextField *sHdr = [NSTextField labelWithString:@"Voice snippets"];
    sHdr.font = dw_ui(13.0);
    sHdr.textColor = dw_ink(0.92);
    sHdr.frame = NSMakeRect(16.0, 14.0, 220.0, 17.0);
    [snipCard addSubview:sHdr];

    NSTextField *sSub = [NSTextField labelWithString:@"Speak a short trigger phrase to expand links, emails, or templates."];
    sSub.font = dw_ui(11.5);
    sSub.textColor = dw_ink(0.48);
    sSub.frame = NSMakeRect(16.0, 33.0, innerW - 32.0, 15.0);
    [snipCard addSubview:sSub];

    CGFloat trigW = floor((innerW - 134.0) * 0.38);
    CGFloat expW = (innerW - 134.0) - trigW;
    self.snipTrigField = dw_make_input(NSMakeRect(16.0, 58.0, trigW, 30.0), @"Trigger (e.g. my booking link)");
    self.snipExpField = dw_make_input(NSMakeRect(16.0 + trigW + 24.0, 58.0, expW, 30.0), @"Expanded text (e.g. https://cal.com/you)");
    self.snipTrigField.delegate = self;
    self.snipExpField.delegate = self;
    [snipCard addSubview:self.snipTrigField];
    [snipCard addSubview:self.snipExpField];

    NSTextField *arr2 = [NSTextField labelWithString:@"→"];
    arr2.font = dw_ui(12.5);
    arr2.textColor = dw_ink(0.42);
    arr2.alignment = NSTextAlignmentCenter;
    arr2.frame = NSMakeRect(16.0 + trigW + 2.0, 65.0, 20.0, 16.0);
    [snipCard addSubview:arr2];

    DWButton *addSnipBtn = [[DWButton alloc] initWithFrame:NSMakeRect(innerW - 82.0, 58.0, 66.0, 30.0) label:@"Add" style:DWBtnSecondary];
    addSnipBtn.onClick = ^{ [weakSelf submitSnippetEntry]; };
    [snipCard addSubview:addSnipBtn];

    CGFloat sy = 100.0;
    if (snipList.count == 0) {
        NSTextField *e = [NSTextField labelWithString:@"No voice snippets configured."];
        e.font = dw_ui(12.0);
        e.textColor = dw_ink(0.42);
        e.frame = NSMakeRect(16.0, sy + 8.0, 280.0, 16.0);
        [snipCard addSubview:e];
    } else {
        for (NSDictionary *ent in snipList) {
            NSString *k = ent[@"trigger"] ?: @"";
            NSString *v = ent[@"expansion"] ?: @"";
            DWFlippedView *hr = [[DWFlippedView alloc] initWithFrame:NSMakeRect(16.0, sy, innerW - 32.0, 1.0)];
            hr.bgColor = dw_ink(0.07);
            [snipCard addSubview:hr];

            NSTextField *rowLbl = [NSTextField labelWithString:[NSString stringWithFormat:@"%@  →  %@", k, v]];
            rowLbl.font = dw_ui(12.5);
            rowLbl.textColor = dw_ink(0.86);
            rowLbl.lineBreakMode = NSLineBreakByTruncatingTail;
            rowLbl.frame = NSMakeRect(16.0, sy + 11.0, innerW - 110.0, 16.0);
            [snipCard addSubview:rowLbl];

            DWButton *rm = [[DWButton alloc] initWithFrame:NSMakeRect(innerW - 82.0, sy + 7.0, 66.0, 24.0) label:@"Remove" style:DWBtnDangerQuiet];
            rm.onClick = ^{
                if (weakSelf.cbs.on_remove_snippet) weakSelf.cbs.on_remove_snippet([k UTF8String]);
            };
            [snipCard addSubview:rm];
            sy += 38.0;
        }
    }
    [doc addSubview:snipCard];
    y += snipCardH + 24.0;

    doc.frame = NSMakeRect(0, 0, W, fmax(H, y));
    scroll.documentView = doc;
    [self.contentHost addSubview:scroll];
}

/* =========================================================================
 * TAB 3: ENGINE & MODES (ASR Tiles, Switches, Flat Dropdown, Trigger)
 * ========================================================================= */

- (void)addToggleRowIn:(NSView *)card y:(CGFloat)y width:(CGFloat)w title:(NSString *)title sub:(NSString *)sub on:(BOOL)on key:(NSString *)key {
    NSTextField *tl = [NSTextField labelWithString:title];
    tl.font = dw_ui(12.5);
    tl.textColor = dw_ink(0.92);
    tl.frame = NSMakeRect(16.0, y, w - 92.0, 16.0);
    [card addSubview:tl];

    NSTextField *sl = [NSTextField labelWithString:sub];
    sl.font = dw_ui(11.5);
    sl.textColor = dw_ink(0.46);
    sl.lineBreakMode = NSLineBreakByTruncatingTail;
    sl.frame = NSMakeRect(16.0, y + 17.0, w - 92.0, 15.0);
    [card addSubview:sl];

    __weak typeof(self) weakSelf = self;
    DWToggleSwitch *sw = [[DWToggleSwitch alloc] initWithFrame:NSMakeRect(w - 56.0, y + 4.0, 40.0, 24.0) on:on];
    sw.onToggle = ^(BOOL newVal) {
        if (weakSelf.cbs.on_set_bool) weakSelf.cbs.on_set_bool([key UTF8String], newVal ? 1 : 0);
    };
    [card addSubview:sw];
}

- (void)buildEngineTab {
    CGFloat W = self.contentHost.bounds.size.width;
    CGFloat H = self.contentHost.bounds.size.height;
    CGFloat pad = 26.0;
    CGFloat innerW = W - pad * 2.0;

    NSScrollView *scroll = [[NSScrollView alloc] initWithFrame:NSMakeRect(0, 0, W, H)];
    scroll.hasVerticalScroller = YES;
    scroll.autohidesScrollers = YES;
    scroll.drawsBackground = NO;
    scroll.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;

    DWFlippedView *doc = [[DWFlippedView alloc] initWithFrame:NSMakeRect(0, 0, W, H)];
    CGFloat y = 26.0;
    __weak typeof(self) weakSelf = self;

    NSTextField *title = [NSTextField labelWithString:@"Engine and modes"];
    title.attributedStringValue = dw_tracked(@"Engine and modes", dw_display(22.0), dw_ink(0.96), -0.3);
    title.frame = NSMakeRect(pad, y, 320.0, 28.0);
    [doc addSubview:title];
    y += 38.0;

    /* Card 1: Local Models */
    CGFloat engCardH = 242.0;
    DWCardView *engCard = [[DWCardView alloc] initWithFrame:NSMakeRect(pad, y, innerW, engCardH)];
    NSTextField *eHdr = [NSTextField labelWithString:@"Local models"];
    eHdr.font = dw_ui(13.0);
    eHdr.textColor = dw_ink(0.92);
    eHdr.frame = NSMakeRect(16.0, 12.0, 200.0, 16.0);
    [engCard addSubview:eHdr];

    NSTextField *asrLbl = [NSTextField labelWithString:@"Speech engine (ASR)"];
    asrLbl.font = dw_ui(11.5);
    asrLbl.textColor = dw_ink(0.50);
    asrLbl.frame = NSMakeRect(16.0, 35.0, 200.0, 15.0);
    [engCard addSubview:asrLbl];

    NSString *curAsr = self.state[@"asr_engine"] ?: @"nemotron-ane";
    NSArray *asrs = @[
        @[@"nemotron-ane", @"Nemotron ANE",  @"160ms · fastest"],
        @[@"nemotron",     @"Nemotron ONNX", @"2.25% WER"],
        @[@"parakeet",     @"Parakeet TDT",  @"25 languages"],
        @[@"apple",        @"Apple Speech",  @"Built-in"],
    ];
    CGFloat tileGap = 10.0;
    CGFloat tileW = floor((innerW - 32.0 - tileGap * 3.0) / 4.0);
    for (NSInteger i = 0; i < 4; i++) {
        NSArray *t = asrs[(NSUInteger)i];
        NSString *code = t[0];
        CGFloat tx = 16.0 + i * (tileW + tileGap);
        CGFloat tw = (i == 3) ? (innerW - 16.0 - tx) : tileW;
        DWSelectableTile *tile = [[DWSelectableTile alloc] initWithFrame:NSMakeRect(tx, 54.0, tw, 46.0)
                                                                   title:t[1]
                                                                     sub:t[2]
                                                                  active:[curAsr isEqualToString:code]];
        tile.onClick = ^{
            if (weakSelf.cbs.on_set_string) weakSelf.cbs.on_set_string("asr_engine", [code UTF8String]);
        };
        [engCard addSubview:tile];
    }

    DWFlippedView *hr1 = [[DWFlippedView alloc] initWithFrame:NSMakeRect(16.0, 111.0, innerW - 32.0, 1.0)];
    hr1.bgColor = dw_ink(0.07);
    [engCard addSubview:hr1];

    BOOL llmOn = [self.state[@"llm_enabled"] boolValue];
    [self addToggleRowIn:engCard y:121.0 width:innerW
                   title:@"AI reformatting (Metal llama.cpp)"
                     sub:@"Removes fillers, resolves self-corrections, and formats punctuation locally."
                      on:llmOn key:@"llm_enabled"];

    NSTextField *mLbl = [NSTextField labelWithString:@"Local LLM (.gguf)"];
    mLbl.font = dw_ui(11.5);
    mLbl.textColor = dw_ink(0.50);
    mLbl.frame = NSMakeRect(16.0, 158.0, 180.0, 15.0);
    [engCard addSubview:mLbl];

    NSArray<NSString *> *ggufs = self.state[@"gguf_models"] ?: self.state[@"ggufs"] ?: @[];
    NSString *curLlm = self.state[@"llm_model"] ?: @"";
    DWDropdownButton *llmDrop = [[DWDropdownButton alloc] initWithFrame:NSMakeRect(16.0, 176.0, innerW - 238.0, 26.0)];
    if (ggufs.count == 0) {
        llmDrop.items = @[@"No .gguf models installed"];
        llmDrop.selectedIndex = 0;
        llmDrop.enabled = NO;
    } else {
        llmDrop.items = ggufs;
        NSInteger idx = (NSInteger)[ggufs indexOfObject:curLlm];
        llmDrop.selectedIndex = (idx == NSNotFound) ? 0 : idx;
        llmDrop.onSelect = ^(NSInteger idx2, NSString *sel) {
            (void)idx2;
            if (sel.length > 0 && weakSelf.cbs.on_set_string) {
                weakSelf.cbs.on_set_string("llm_model", [sel UTF8String]);
            }
        };
    }
    [engCard addSubview:llmDrop];

    DWButton *dlBtn = [[DWButton alloc] initWithFrame:NSMakeRect(innerW - 212.0, 176.0, 112.0, 26.0) label:@"Download stack" style:DWBtnSecondary];
    dlBtn.onClick = ^{
        if (weakSelf.cbs.on_download_preset) weakSelf.cbs.on_download_preset("recommended");
    };
    [engCard addSubview:dlBtn];

    DWButton *dirBtn = [[DWButton alloc] initWithFrame:NSMakeRect(innerW - 92.0, 176.0, 76.0, 26.0) label:@"Folder…" style:DWBtnSecondary];
    dirBtn.onClick = ^{
        if (weakSelf.cbs.on_open_models_dir) weakSelf.cbs.on_open_models_dir();
    };
    [engCard addSubview:dirBtn];

    NSString *llmMode = self.state[@"llm_mode"] ?: @"auto";
    NSTextField *gLbl = [NSTextField labelWithString:@"LLM gate"];
    gLbl.font = dw_ui(11.5);
    gLbl.textColor = dw_ink(0.50);
    gLbl.frame = NSMakeRect(16.0, 214.0, 72.0, 15.0);
    [engCard addSubview:gLbl];

    DWButton *gAuto = [[DWButton alloc] initWithFrame:NSMakeRect(92.0, 209.0, 166.0, 24.0) label:@"Auto (skip clean short)" style:DWBtnSecondary];
    gAuto.activeState = ![llmMode isEqualToString:@"always"];
    gAuto.onClick = ^{ if (weakSelf.cbs.on_set_string) weakSelf.cbs.on_set_string("llm_mode", "auto"); };
    [engCard addSubview:gAuto];

    DWButton *gAlways = [[DWButton alloc] initWithFrame:NSMakeRect(266.0, 209.0, 82.0, 24.0) label:@"Always" style:DWBtnSecondary];
    gAlways.activeState = [llmMode isEqualToString:@"always"];
    gAlways.onClick = ^{ if (weakSelf.cbs.on_set_string) weakSelf.cbs.on_set_string("llm_mode", "always"); };
    [engCard addSubview:gAlways];

    [doc addSubview:engCard];
    y += engCardH + 12.0;

    /* Card 2: Adaptive Behavior */
    CGFloat verCardH = 198.0;
    DWCardView *verCard = [[DWCardView alloc] initWithFrame:NSMakeRect(pad, y, innerW, verCardH)];
    NSTextField *vHdr = [NSTextField labelWithString:@"Adaptive behavior"];
    vHdr.font = dw_ui(13.0);
    vHdr.textColor = dw_ink(0.92);
    vHdr.frame = NSMakeRect(16.0, 12.0, 200.0, 16.0);
    [verCard addSubview:vHdr];

    [self addToggleRowIn:verCard y:35.0 width:innerW
                   title:@"Auto app profiles"
                     sub:@"Code formatting in IDEs and terminals, casual tone in chat apps, formal in Mail and Docs."
                      on:[self.state[@"auto_app_profiles"] boolValue] key:@"auto_app_profiles"];

    [self addToggleRowIn:verCard y:76.0 width:innerW
                   title:@"Edit by voice (selected-text transform)"
                     sub:@"Highlight text and say \"make this concise\", \"turn into bullets\", or \"translate to Spanish\"."
                      on:[self.state[@"voice_transform"] boolValue] key:@"voice_transform"];

    [self addToggleRowIn:verCard y:117.0 width:innerW
                   title:@"Live HUD preview"
                     sub:@"Show a quiet single-line streaming transcript above the waveform bar while speaking."
                      on:[self.state[@"live_preview"] boolValue] key:@"live_preview"];

    DWFlippedView *hr2 = [[DWFlippedView alloc] initWithFrame:NSMakeRect(16.0, 156.0, innerW - 32.0, 1.0)];
    hr2.bgColor = dw_ink(0.07);
    [verCard addSubview:hr2];

    NSString *curStyle = self.state[@"style_preset"] ?: @"formal";
    NSTextField *stLbl = [NSTextField labelWithString:@"Default style"];
    stLbl.font = dw_ui(11.5);
    stLbl.textColor = dw_ink(0.50);
    stLbl.frame = NSMakeRect(16.0, 170.0, 82.0, 15.0);
    [verCard addSubview:stLbl];

    NSArray *styles = @[@[@"formal", @"Formal"], @[@"casual", @"Casual"], @[@"very_casual", @"Very casual"]];
    CGFloat sx = 104.0;
    for (NSArray *sp in styles) {
        NSString *sc = sp[0];
        CGFloat sw = ([sc isEqualToString:@"very_casual"]) ? 104.0 : 84.0;
        DWButton *sb = [[DWButton alloc] initWithFrame:NSMakeRect(sx, 165.0, sw, 24.0) label:sp[1] style:DWBtnSecondary];
        sb.activeState = [curStyle isEqualToString:sc];
        sb.onClick = ^{ if (weakSelf.cbs.on_set_string) weakSelf.cbs.on_set_string("style_preset", [sc UTF8String]); };
        [verCard addSubview:sb];
        sx += sw + 8.0;
    }

    [doc addSubview:verCard];
    y += verCardH + 12.0;

    /* Card 3: Trigger & Permissions */
    CGFloat hkCardH = 114.0;
    DWCardView *hkCard = [[DWCardView alloc] initWithFrame:NSMakeRect(pad, y, innerW, hkCardH)];
    NSTextField *hHdr = [NSTextField labelWithString:@"Trigger and permissions"];
    hHdr.font = dw_ui(13.0);
    hHdr.textColor = dw_ink(0.92);
    hHdr.frame = NSMakeRect(16.0, 12.0, 220.0, 16.0);
    [hkCard addSubview:hHdr];

    BOOL isToggle = ([self.state[@"hotkey_mode"] integerValue] == 1);
    DWButton *pttBtn = [[DWButton alloc] initWithFrame:NSMakeRect(16.0, 36.0, 124.0, 26.0) label:@"Push to talk" style:DWBtnSecondary];
    pttBtn.activeState = !isToggle;
    pttBtn.onClick = ^{ if (weakSelf.cbs.on_set_string) weakSelf.cbs.on_set_string("hotkey_mode", "push_to_talk"); };
    [hkCard addSubview:pttBtn];

    DWButton *togBtn = [[DWButton alloc] initWithFrame:NSMakeRect(148.0, 36.0, 120.0, 26.0) label:@"Toggle mode" style:DWBtnSecondary];
    togBtn.activeState = isToggle;
    togBtn.onClick = ^{ if (weakSelf.cbs.on_set_string) weakSelf.cbs.on_set_string("hotkey_mode", "toggle"); };
    [hkCard addSubview:togBtn];

    NSString *tLblStr = [NSString stringWithFormat:@"Trigger: %@", self.state[@"trigger_label"] ?: @"Fn"];
    NSTextField *tLbl = [NSTextField labelWithString:tLblStr];
    tLbl.font = dw_num(12.0);
    tLbl.textColor = dw_ink(0.68);
    tLbl.lineBreakMode = NSLineBreakByTruncatingTail;
    tLbl.frame = NSMakeRect(284.0, 41.0, fmax(80.0, innerW - 144.0 - 284.0 - 12.0), 16.0);
    [hkCard addSubview:tLbl];

    DWButton *recBtn = [[DWButton alloc] initWithFrame:NSMakeRect(innerW - 144.0, 36.0, 128.0, 26.0) label:@"Record custom key" style:DWBtnSecondary];
    recBtn.onClick = ^{ if (weakSelf.cbs.on_record_trigger) weakSelf.cbs.on_record_trigger(); };
    [hkCard addSubview:recBtn];

    DWFlippedView *hr3 = [[DWFlippedView alloc] initWithFrame:NSMakeRect(16.0, 73.0, innerW - 32.0, 1.0)];
    hr3.bgColor = dw_ink(0.07);
    [hkCard addSubview:hr3];

    BOOL axOk = ![self.state[@"needs_accessibility"] boolValue];
    NSTextField *axLbl = [NSTextField labelWithString:(axOk ? @"Accessibility: Granted (auto-paste active)"
                                                            : @"Accessibility: Missing (clipboard fallback only)")];
    axLbl.font = dw_num(11.5);
    axLbl.textColor = axOk ? dw_green_hi(0.92) : dw_red(0.94);
    axLbl.lineBreakMode = NSLineBreakByTruncatingTail;
    axLbl.frame = NSMakeRect(16.0, 84.0, innerW - 172.0, 16.0);
    [hkCard addSubview:axLbl];

    if (!axOk) {
        DWButton *axBtn = [[DWButton alloc] initWithFrame:NSMakeRect(innerW - 144.0, 80.0, 128.0, 24.0) label:@"Open Settings" style:DWBtnPrimary];
        axBtn.onClick = ^{ if (weakSelf.cbs.on_open_accessibility) weakSelf.cbs.on_open_accessibility(); };
        [hkCard addSubview:axBtn];
    }

    [doc addSubview:hkCard];
    y += hkCardH + 20.0;

    doc.frame = NSMakeRect(0, 0, W, fmax(H, y));
    scroll.documentView = doc;
    [self.contentHost addSubview:scroll];
}

@end

/* =========================================================================
 * C FFI Exports
 * ========================================================================= */

void ff_dashboard_init(const FFDashboardCallbacks *cbs) {
    FFDashboardCallbacks copy = cbs ? *cbs : (FFDashboardCallbacks){0};
    dispatch_async(dispatch_get_main_queue(), ^{
        g_dash = [[DWDashboardController alloc] initWithCallbacks:copy];
    });
}

void ff_dashboard_show(int32_t tab) {
    dispatch_async(dispatch_get_main_queue(), ^{
        if (!g_dash) g_dash = [[DWDashboardController alloc] initWithCallbacks:(FFDashboardCallbacks){0}];
        [g_dash showWithTab:tab];
    });
}

void ff_dashboard_update_json(const char *state_json) {
    if (!state_json) return;
    NSData *data = [NSData dataWithBytes:state_json length:strlen(state_json)];
    dispatch_async(dispatch_get_main_queue(), ^{
        if (!g_dash) return;
        NSError *err = nil;
        id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:&err];
        if ([obj isKindOfClass:[NSDictionary class]]) {
            [g_dash applyStateDict:(NSDictionary *)obj];
        }
    });
}

void ff_dashboard_theme_changed(void) {
    dispatch_async(dispatch_get_main_queue(), ^{
        if (g_dash) [g_dash refreshThemeAppearance];
    });
}
