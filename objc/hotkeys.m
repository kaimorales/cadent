/* Native macOS zero-permission global hotkey layer:
 *   1. Carbon RegisterEventHotKey (HIToolbox) for non-modifier keys & shortcuts
 *      (Option+Space, Control+Space, F1..F20, etc.) — fires both Pressed & Released
 *      globally with ZERO Accessibility and ZERO Input Monitoring permissions.
 *   2. NSEvent Global + Local FlagsChanged monitor for modifier keys (Fn, Right Option,
 *      Left Option, Right Command, Right Control, Right Shift, Caps Lock) when CGEventTap
 *      is not active — zero zombie taps, zero CGEventTap timeouts.
 *   3. Local/Global key capture support for "Record custom key…".
 */

#import <Cocoa/Cocoa.h>
#import <Carbon/Carbon.h>
#import <stdint.h>
#import "macos_bridge.h"

static void (*g_on_carbon_hk)(int32_t pressed, int32_t keycode, uint64_t cg_flags) = NULL;
static void (*g_on_flags_cb)(int32_t keycode, uint64_t cg_flags) = NULL;

static EventHandlerRef g_carbon_handler = NULL;
static NSMutableArray<NSValue *> *g_carbon_refs = nil;
static NSMutableDictionary<NSNumber *, NSArray<NSNumber *> *> *g_carbon_meta = nil;
static uint32_t g_next_hk_id = 1;

static id g_global_flags_mon = nil;
static id g_local_flags_mon = nil;
static int32_t g_flags_monitor_enabled = 1;

static uint32_t cg_flags_to_carbon_mods(uint64_t f) {
    uint32_t m = 0;
    if (f & 0x00100000ULL) m |= cmdKey;
    if (f & 0x00080000ULL) m |= optionKey;
    if (f & 0x00040000ULL) m |= controlKey;
    if (f & 0x00020000ULL) m |= shiftKey;
    return m;
}

static OSStatus carbon_hk_callback(EventHandlerCallRef next, EventRef ev, void *ud) {
    (void)next;
    (void)ud;
    if (!g_on_carbon_hk) return noErr;

    EventHotKeyID hkid = {0, 0};
    OSStatus st = GetEventParameter(ev, kEventParamDirectObject, typeEventHotKeyID,
                                    NULL, sizeof(hkid), NULL, &hkid);
    if (st != noErr) return noErr;

    UInt32 kind = GetEventKind(ev);
    int32_t pressed = (kind == kEventHotKeyPressed) ? 1 : 0;
    NSArray<NSNumber *> *meta = g_carbon_meta[@(hkid.id)];
    if (meta && meta.count == 2) {
        g_on_carbon_hk(pressed, [meta[0] intValue], [meta[1] unsignedLongLongValue]);
    }
    return noErr;
}

static void ensure_carbon_handler(void) {
    if (g_carbon_handler) return;
    g_carbon_refs = [NSMutableArray array];
    g_carbon_meta = [NSMutableDictionary dictionary];
    EventTypeSpec specs[2] = {
        { kEventClassKeyboard, kEventHotKeyPressed },
        { kEventClassKeyboard, kEventHotKeyReleased },
    };
    InstallApplicationEventHandler(carbon_hk_callback, 2, specs, NULL, &g_carbon_handler);
}

static void dispatch_flags_event(NSEvent *ev) {
    if (!g_flags_monitor_enabled || !g_on_flags_cb || !ev) return;
    uint64_t flags = (uint64_t)ev.modifierFlags;
    int32_t kc = (int32_t)ev.keyCode;
    g_on_flags_cb(kc, flags);
}

void ff_hotkeys_init(void (*on_carbon_hk)(int32_t pressed, int32_t keycode, uint64_t cg_flags),
                     void (*on_flags_changed)(int32_t keycode, uint64_t cg_flags)) {
    g_on_carbon_hk = on_carbon_hk;
    g_on_flags_cb = on_flags_changed;

    void (^setup)(void) = ^{
        ensure_carbon_handler();
        if (!g_global_flags_mon) {
            g_global_flags_mon = [NSEvent addGlobalMonitorForEventsMatchingMask:NSEventMaskFlagsChanged
                                                                        handler:^(NSEvent *ev) {
                dispatch_flags_event(ev);
            }];
        }
        if (!g_local_flags_mon) {
            g_local_flags_mon = [NSEvent addLocalMonitorForEventsMatchingMask:NSEventMaskFlagsChanged
                                                                      handler:^NSEvent *(NSEvent *ev) {
                dispatch_flags_event(ev);
                return ev;
            }];
        }
    };

    if ([NSThread isMainThread]) {
        setup();
    } else {
        dispatch_async(dispatch_get_main_queue(), setup);
    }
}

void ff_hotkeys_set_flags_monitor_enabled(int32_t enabled) {
    g_flags_monitor_enabled = enabled ? 1 : 0;
}

void ff_hotkeys_clear_carbon(void) {
    void (^clear)(void) = ^{
        if (g_carbon_refs) {
            for (NSValue *v in g_carbon_refs) {
                EventHotKeyRef ref = (EventHotKeyRef)[v pointerValue];
                if (ref) UnregisterEventHotKey(ref);
            }
            [g_carbon_refs removeAllObjects];
        }
        [g_carbon_meta removeAllObjects];
    };
    if ([NSThread isMainThread]) {
        clear();
    } else {
        dispatch_async(dispatch_get_main_queue(), clear);
    }
}

void ff_hotkeys_register_carbon(int32_t keycode, uint64_t cg_flags) {
    void (^reg)(void) = ^{
        ensure_carbon_handler();
        uint32_t cid = g_next_hk_id++;
        EventHotKeyID hkid = { 'CDNT', cid };
        EventHotKeyRef ref = NULL;
        uint32_t mods = cg_flags_to_carbon_mods(cg_flags);
        OSStatus st = RegisterEventHotKey((UInt32)keycode, mods, hkid,
                                          GetApplicationEventTarget(), 0, &ref);
        if (st == noErr && ref) {
            [g_carbon_refs addObject:[NSValue valueWithPointer:ref]];
            g_carbon_meta[@(cid)] = @[@(keycode), @(cg_flags)];
        }
    };
    if ([NSThread isMainThread]) {
        reg();
    } else {
        dispatch_async(dispatch_get_main_queue(), reg);
    }
}
