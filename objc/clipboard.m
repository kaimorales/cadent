#import <Cocoa/Cocoa.h>
#import <ApplicationServices/ApplicationServices.h>
#import <stdlib.h>
#import <string.h>
#import "macos_bridge.h"

void ff_free_str(char *s) {
    free(s);
}

int32_t ff_accessibility_trusted(int32_t prompt) {
    @autoreleasepool {
        if (prompt) {
            NSDictionary *opts = @{(__bridge id)kAXTrustedCheckOptionPrompt: @YES};
            return AXIsProcessTrustedWithOptions((__bridge CFDictionaryRef)opts) ? 1 : 0;
        }
        return AXIsProcessTrusted() ? 1 : 0;
    }
}

void ff_open_accessibility_settings(void) {
    dispatch_async(dispatch_get_main_queue(), ^{
        NSURL *url = [NSURL URLWithString:@"x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"];
        if (url) {
            [[NSWorkspace sharedWorkspace] openURL:url];
        }
    });
}

char *ff_frontmost_app_name(void) {
    @autoreleasepool {
        NSRunningApplication *app = [[NSWorkspace sharedWorkspace] frontmostApplication];
        NSString *name = app.localizedName ?: @"";
        return strdup([name UTF8String]);
    }
}

int32_t ff_frontmost_app_pid(void) {
    @autoreleasepool {
        NSRunningApplication *app = [[NSWorkspace sharedWorkspace] frontmostApplication];
        return app ? (int32_t)app.processIdentifier : -1;
    }
}

/* Preserves EVERY pasteboard item and ALL its data types (images, RTF, URLs, files, text). */
struct FFClipboardSnapshot {
    void *items_retained; /* CFBridgingRetain(NSArray<NSDictionary<NSPasteboardType, NSData *> *> *) */
};

FFClipboardSnapshot *ff_clipboard_snapshot(void) {
    @autoreleasepool {
        NSPasteboard *pb = [NSPasteboard generalPasteboard];
        NSArray<NSPasteboardItem *> *items = pb.pasteboardItems;
        NSMutableArray<NSDictionary<NSPasteboardType, NSData *> *> *saved =
            [NSMutableArray arrayWithCapacity:items.count];

        for (NSPasteboardItem *item in items) {
            NSMutableDictionary<NSPasteboardType, NSData *> *entry = [NSMutableDictionary dictionary];
            for (NSPasteboardType type in item.types) {
                /* Skip huge/transient promised types that could block other apps */
                if ([type isEqualToString:@"com.apple.pasteboard.promised-file-content-type"]) {
                    continue;
                }
                NSData *data = [item dataForType:type];
                if (data) {
                    entry[type] = data;
                }
            }
            if (entry.count > 0) {
                [saved addObject:entry];
            }
        }

        FFClipboardSnapshot *snap = (FFClipboardSnapshot *)malloc(sizeof(FFClipboardSnapshot));
        if (!snap) return NULL;
        snap->items_retained = (void *)CFBridgingRetain(saved);
        return snap;
    }
}

int64_t ff_clipboard_write_text(const char *utf8) {
    @autoreleasepool {
        NSPasteboard *pb = [NSPasteboard generalPasteboard];
        [pb clearContents];
        NSString *str = utf8 ? [NSString stringWithUTF8String:utf8] : @"";
        if (str) {
            [pb setString:str forType:NSPasteboardTypeString];
        }
        return (int64_t)pb.changeCount;
    }
}

int64_t ff_clipboard_change_count(void) {
    @autoreleasepool {
        return (int64_t)[NSPasteboard generalPasteboard].changeCount;
    }
}

char *ff_clipboard_read_text(void) {
    @autoreleasepool {
        NSPasteboard *pb = [NSPasteboard generalPasteboard];
        NSString *str = [pb stringForType:NSPasteboardTypeString];
        return str ? strdup([str UTF8String]) : NULL;
    }
}

void ff_clipboard_restore(FFClipboardSnapshot *snap, int64_t expected_change_count) {
    if (!snap) return;
    @autoreleasepool {
        NSPasteboard *pb = [NSPasteboard generalPasteboard];
        NSArray<NSDictionary<NSPasteboardType, NSData *> *> *saved =
            (__bridge_transfer NSArray *)snap->items_retained;
        snap->items_retained = NULL;
        free(snap);

        /* Do not clobber if the user copied something newer. */
        if (expected_change_count >= 0 && (int64_t)pb.changeCount != expected_change_count) {
            return;
        }
        [pb clearContents];
        if (saved.count == 0) {
            return;
        }
        NSMutableArray<NSPasteboardItem *> *newItems = [NSMutableArray arrayWithCapacity:saved.count];
        for (NSDictionary<NSPasteboardType, NSData *> *entry in saved) {
            NSPasteboardItem *item = [[NSPasteboardItem alloc] init];
            for (NSPasteboardType type in entry) {
                [item setData:entry[type] forType:type];
            }
            [newItems addObject:item];
        }
        [pb writeObjects:newItems];
    }
}

void ff_clipboard_free(FFClipboardSnapshot *snap) {
    if (!snap) return;
    @autoreleasepool {
        if (snap->items_retained) {
            (void)(__bridge_transfer id)snap->items_retained;
            snap->items_retained = NULL;
        }
        free(snap);
    }
}
