// BitLUT 对话 - 原生 macOS 启动外壳
//
// 双击 App 时由 LaunchServices 启动本进程（真正的 Cocoa 应用，可正常响应
// AppleEvent/重新打开事件）。它异步调用 Resources/launcher.sh 完成真正的
// 启动逻辑（单实例检测、优先内置 Python、启动本地服务、打开浏览器），
// 自身留在事件循环中直到服务退出，避免 Finder 报「应用程序没有响应」。

#import <Cocoa/Cocoa.h>

static NSString *LauncherScriptPath(void) {
    return [[NSBundle mainBundle] pathForResource:@"launcher" ofType:@"sh"];
}

static NSTask *StartHelperTask(void) {
    NSString *script = LauncherScriptPath();
    if (script == nil || ![[NSFileManager defaultManager] isExecutableFileAtPath:@"/bin/bash"]) {
        return nil;
    }
    NSTask *task = [[NSTask alloc] init];
    task.launchPath = @"/bin/bash";
    task.arguments = @[ script ];
    NSError *err = nil;
    if (![task launchAndReturnError:&err]) {
        return nil;
    }
    return task;
}

@interface BitLUTAppDelegate : NSObject <NSApplicationDelegate>
@property (strong) NSTask *primaryTask;
@property (strong) NSMutableArray<NSTask *> *reopenTasks;
@end

@implementation BitLUTAppDelegate

- (instancetype)init {
    self = [super init];
    if (self) {
        _reopenTasks = [NSMutableArray array];
    }
    return self;
}

- (void)applicationDidFinishLaunching:(NSNotification *)notification {
    (void)notification;
    NSTask *task = StartHelperTask();
    if (task == nil) {
        [NSApp terminate:nil];
        return;
    }
    self.primaryTask = task;
    __weak typeof(self) weakSelf = self;
    task.terminationHandler = ^(NSTask *finished) {
        dispatch_async(dispatch_get_main_queue(), ^{
            __strong typeof(weakSelf) strongSelf = weakSelf;
            if (strongSelf == nil) {
                return;
            }
            if (strongSelf.primaryTask == finished) {
                // 服务已退出（页面点「退出」）或本次启动流程结束（例如已有实例）
                strongSelf.primaryTask = nil;
                [NSApp terminate:nil];
            }
        });
    };
}

// 再次双击已在运行的 App 时，LaunchServices 会发送 reopen 事件。
// 另起一个启动脚本实例：它会检测到已运行的服务并直接打开页面，然后退出。
- (BOOL)applicationShouldHandleReopen:(NSApplication *)sender hasVisibleWindows:(BOOL)flag {
    (void)sender;
    (void)flag;
    NSTask *task = StartHelperTask();
    if (task == nil) {
        return NO;
    }
    [self.reopenTasks addObject:task];
    __weak typeof(self) weakSelf = self;
    task.terminationHandler = ^(NSTask *finished) {
        dispatch_async(dispatch_get_main_queue(), ^{
            __strong typeof(weakSelf) strongSelf = weakSelf;
            [strongSelf.reopenTasks removeObject:finished];
        });
    };
    return NO;
}

- (BOOL)applicationSupportsSecureRestorableState:(NSApplication *)app {
    (void)app;
    return YES;
}

@end

int main(int argc, const char *argv[]) {
    (void)argc;
    (void)argv;
    @autoreleasepool {
        NSApplication *app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyAccessory];
        BitLUTAppDelegate *delegate = [[BitLUTAppDelegate alloc] init];
        app.delegate = delegate;
        [app run];
    }
    return 0;
}
