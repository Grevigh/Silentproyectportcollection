// Win32 USER32 bridge for Silent Hill 3 (PC) -> SDL3 / Android window & event loop
#include "win32/win32_bridge.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>

#include "core/log.h"
#include "core/runtime_host.h"
#include "kernel/memory.h"

using namespace kernel;

namespace win32 {

namespace {

constexpr uint32_t kMainHwnd = 0x00011000u;
uint32_t g_wndproc = 0;
std::thread::id g_gui_tid{};
uint32_t g_win_w = 1024;
uint32_t g_win_h = 768;
bool g_quit = false;

std::atomic<int32_t> g_cursor_x{-1};
std::atomic<int32_t> g_cursor_y{-1};
std::atomic<uint32_t> g_cursor_btns{0};
std::atomic<bool> g_cursor_active{false};

struct Msg {
    uint32_t hwnd, msg, wparam, lparam;
};
std::mutex g_msg_lock;
std::deque<Msg> g_msgs;

// Minimal printf-style formatter reading variadic args from guest stack
std::string FormatGuestArgs(const char* fmt, uint32_t va_args_ptr) {
    std::string out;
    uint32_t p = va_args_ptr;
    for (const char* s = fmt; *s; ++s) {
        if (*s != '%') {
            out += *s;
            continue;
        }
        ++s;
        if (*s == '%') { out += '%'; continue; }
        // Parse optional flags/width/precision
        std::string spec = "%";
        while (*s && (*s == '-' || *s == '+' || *s == ' ' || *s == '0' || *s == '#' ||
                      (*s >= '0' && *s <= '9') || *s == '.')) {
            spec += *s++;
        }
        if (*s == 'l' || *s == 'h') ++s;
        char c = *s;
        if (!c) break;
        uint32_t v = (p && mem::IsCommitted(p)) ? R32(p) : 0u;
        p += 4u;
        char buf[256] = {};
        if (c == 's') {
            out += v ? ReadCString(v) : "(null)";
        } else if (c == 'd' || c == 'i') {
            spec += 'd';
            std::snprintf(buf, sizeof(buf), spec.c_str(), int32_t(v));
            out += buf;
        } else if (c == 'u' || c == 'x' || c == 'X' || c == 'p') {
            spec += (c == 'p' ? 'X' : c);
            std::snprintf(buf, sizeof(buf), spec.c_str(), v);
            out += buf;
        } else if (c == 'c') {
            out += char(v & 0xFFu);
        }
    }
    return out;
}

}  // namespace

uint32_t MainHwnd() { return kMainHwnd; }
uint32_t MainWindowWidth() { return g_win_w; }
uint32_t MainWindowHeight() { return g_win_h; }
void SetMainWindowSize(uint32_t w, uint32_t h) {
    if (w > 0 && h > 0) { g_win_w = w; g_win_h = h; }
}

void SetVirtualCursorPos(int32_t x, int32_t y) {
    int32_t max_x = std::max<int32_t>(1, int32_t(g_win_w)) - 1;
    int32_t max_y = std::max<int32_t>(1, int32_t(g_win_h)) - 1;
    g_cursor_x.store(std::clamp(x, 0, max_x), std::memory_order_relaxed);
    g_cursor_y.store(std::clamp(y, 0, max_y), std::memory_order_relaxed);
}
void GetVirtualCursorPos(int32_t& x, int32_t& y) {
    int32_t cx = g_cursor_x.load(std::memory_order_relaxed);
    int32_t cy = g_cursor_y.load(std::memory_order_relaxed);
    x = (cx >= 0) ? cx : int32_t(g_win_w / 2);
    y = (cy >= 0) ? cy : int32_t(g_win_h / 2);
}
void SetVirtualCursorButtons(bool lbutton, bool rbutton, bool mbutton) {
    uint32_t m = (lbutton ? 1u : 0u) | (rbutton ? 2u : 0u) | (mbutton ? 4u : 0u);
    g_cursor_btns.store(m, std::memory_order_relaxed);
}
void SetVirtualCursorActive(bool active) {
    g_cursor_active.store(active, std::memory_order_relaxed);
    if (!active) g_cursor_btns.store(0u, std::memory_order_relaxed);
}
bool IsVirtualCursorActive() {
    return g_cursor_active.load(std::memory_order_relaxed);
}

WIN32_STDCALL(RegisterClassA, 1) {
    if (a[0] && mem::IsCommitted(a[0] + 8u)) {
        g_wndproc = R32(a[0] + 4u);
        LOGI("user32: RegisterClassA wndproc=%08X", g_wndproc);
    }
    return 0xC001u;
}
WIN32_STDCALL(RegisterClassExA, 1) {
    if (a[0] && mem::IsCommitted(a[0] + 12u)) {
        g_wndproc = R32(a[0] + 8u);
        LOGI("user32: RegisterClassExA wndproc=%08X", g_wndproc);
    }
    return 0xC001u;
}
WIN32_STDCALL(CreateWindowExA, 12) {
    uint32_t w = a[6], h = a[7];
    if (w > 100 && w < 8192 && h > 100 && h < 8192) {
        g_win_w = w;
        g_win_h = h;
    }
    LOGI("user32: CreateWindowExA -> hwnd=%08X (%ux%u)", kMainHwnd, g_win_w, g_win_h);
    g_gui_tid = std::this_thread::get_id();
    if (g_wndproc) {
        CallGuest(ctx, g_wndproc, {kMainHwnd, 0x0001u /*WM_CREATE*/, 0u, 0u});
    }
    return kMainHwnd;
}
WIN32_STDCALL(ShowWindow, 2) {
    if (a[1] != 0u) {
        std::lock_guard<std::mutex> lk(g_msg_lock);
        g_msgs.push_back({kMainHwnd, 0x0005u /*WM_SIZE*/, 0u /*SIZE_RESTORED*/,
                          (g_win_w & 0xFFFFu) | ((g_win_h & 0xFFFFu) << 16)});
        g_msgs.push_back({kMainHwnd, 0x0006u /*WM_ACTIVATE*/, 1u /*WA_ACTIVE*/, 0u});
    }
    return 1u;
}
WIN32_STDCALL(UpdateWindow, 1) { return 1u; }
WIN32_STDCALL(SetForegroundWindow, 1) { return 1u; }
WIN32_STDCALL(GetForegroundWindow, 0) { return kMainHwnd; }
WIN32_STDCALL(SetFocus, 1) { return kMainHwnd; }
WIN32_STDCALL(FindWindowA, 2) { return 0u; }
WIN32_STDCALL(IsIconic, 1) { return br::host::Foreground() ? 0u : 1u; }
WIN32_STDCALL(SetWindowPos, 7) { return 1u; }
WIN32_STDCALL(MoveWindow, 6) {
    uint32_t w = a[3], h = a[4];
    if (w > 100 && w < 8192 && h > 100 && h < 8192) { g_win_w = w; g_win_h = h; }
    return 1u;
}
WIN32_STDCALL(AdjustWindowRect, 3) { return 1u; }
WIN32_STDCALL(AdjustWindowRectEx, 4) { return 1u; }
WIN32_STDCALL(GetWindowRect, 2) {
    if (a[1]) { W32(a[1] + 0, 0); W32(a[1] + 4, 0); W32(a[1] + 8, g_win_w); W32(a[1] + 12, g_win_h); }
    return 1u;
}
WIN32_STDCALL(GetClientRect, 2) {
    if (a[1]) { W32(a[1] + 0, 0); W32(a[1] + 4, 0); W32(a[1] + 8, g_win_w); W32(a[1] + 12, g_win_h); }
    return 1u;
}
WIN32_STDCALL(SetRect, 5) {
    if (a[0]) { W32(a[0] + 0, a[1]); W32(a[0] + 4, a[2]); W32(a[0] + 8, a[3]); W32(a[0] + 12, a[4]); }
    return 1u;
}
WIN32_STDCALL(DestroyWindow, 1) { return 1u; }
WIN32_STDCALL(ValidateRect, 2) { return 1u; }
WIN32_STDCALL(ShowCursor, 1) {
    static int32_t s_cnt = 0;
    s_cnt += a[0] ? 1 : -1;
    return uint32_t(s_cnt);
}
WIN32_STDCALL(LoadCursorA, 2) { return 0x7002u; }
WIN32_STDCALL(LoadCursorFromFileA, 1) { return 0x7003u; }
WIN32_STDCALL(SetClassLongA, 3) { return 0u; }
WIN32_STDCALL(GetIconInfo, 2) {
    if (a[1] && mem::IsCommitted(a[1])) {
        std::memset(HostPtr(a[1]), 0, 20);
        W32(a[1] + 12, 0x8010u);  // hbmMask
        W32(a[1] + 16, 0x8011u);  // hbmColor
    }
    return 1u;
}
WIN32_STDCALL(GetDC, 1) { return 0x8001u; }
WIN32_STDCALL(ReleaseDC, 2) { return 1u; }
WIN32_STDCALL(GetMenu, 1) { return 0u; }
WIN32_STDCALL(LoadMenuA, 2) { return 0u; }
WIN32_STDCALL(GetSubMenu, 2) { return 0u; }
WIN32_STDCALL(DestroyMenu, 1) { return 1u; }
WIN32_STDCALL(TrackPopupMenuEx, 6) { return 0u; }
WIN32_STDCALL(LoadAcceleratorsA, 2) { return 0u; }
WIN32_STDCALL(TranslateAcceleratorA, 3) { return 0u; }
WIN32_STDCALL(GetDlgItem, 2) { return 0u; }
WIN32_STDCALL(EndDialog, 2) { return 1u; }
WIN32_STDCALL(EnableWindow, 2) { return 1u; }
WIN32_STDCALL(DialogBoxParamA, 5) { return 1u; }
WIN32_STDCALL(SendMessageA, 4) {
    if (g_wndproc) return CallGuest(ctx, g_wndproc, {a[0], a[1], a[2], a[3]});
    return 0u;
}
WIN32_STDCALL(ClientToScreen, 2) { return 1u; }
WIN32_STDCALL(ScreenToClient, 2) { return 1u; }
WIN32_STDCALL(GetCursorPos, 1) {
    if (a[0]) {
        int32_t cx = 0, cy = 0;
        GetVirtualCursorPos(cx, cy);
        W32(a[0], uint32_t(cx));
        W32(a[0] + 4, uint32_t(cy));
    }
    return 1u;
}
WIN32_STDCALL(SetCursorPos, 2) {
    SetVirtualCursorPos(int32_t(a[0]), int32_t(a[1]));
    return 1u;
}
WIN32_STDCALL(SetCursor, 1) { return 0u; }
WIN32_STDCALL(ClipCursor, 1) { return 1u; }
WIN32_STDCALL(GetKeyState, 1) {
    uint32_t btns = g_cursor_btns.load(std::memory_order_relaxed);
    // Return 0xFF80 (sets both bit 15 and bit 7): SH3's sub_00600920 tests `al & 0x80` (bit 7)!
    if (a[0] == 1u) return (btns & 1u) ? 0xFF80u : 0u;  // VK_LBUTTON
    if (a[0] == 2u) return (btns & 2u) ? 0xFF80u : 0u;  // VK_RBUTTON
    if (a[0] == 4u) return (btns & 4u) ? 0xFF80u : 0u;  // VK_MBUTTON
    return 0u;
}
WIN32_STDCALL(GetSystemMetrics, 1) {
    switch (a[0]) {
        case 0: return g_win_w;  // SM_CXSCREEN
        case 1: return g_win_h;  // SM_CYSCREEN
        default: return 0u;
    }
}
WIN32_STDCALL(DefWindowProcA, 4) { return 0u; }
WIN32_STDCALL(CallWindowProcA, 5) {
    if (a[0]) return CallGuest(ctx, a[0], {a[1], a[2], a[3], a[4]});
    return 0u;
}
WIN32_STDCALL(GetWindowLongA, 2) { return (int32_t(a[1]) == -4) ? g_wndproc : 0u; }
WIN32_STDCALL(SetWindowLongA, 3) {
    uint32_t prev = 0;
    if (int32_t(a[1]) == -4) { prev = g_wndproc; g_wndproc = a[2]; }
    return prev;
}
WIN32_STDCALL(GetClassLongA, 2) { return 0u; }
WIN32_STDCALL(GetWindowThreadProcessId, 2) {
    if (a[1] && mem::IsCommitted(a[1])) W32(a[1], 1000u);
    return 1u;
}
WIN32_STDCALL(AttachThreadInput, 3) { return 1u; }
WIN32_STDCALL(LoadIconA, 2) { return 0x7001u; }
WIN32_STDCALL(LoadStringA, 4) {
    uint32_t uid = a[1];
    char buf[64];
    int n = std::snprintf(buf, sizeof(buf), "SH3_STR_%u", uid);
    LOGW("user32: LoadStringA(uID=%u) -> '%s'", uid, buf);
    if (a[2] && a[3] > 1) {
        size_t copy = std::min<size_t>(size_t(n), size_t(a[3] - 1));
        std::memcpy(HostPtr(a[2]), buf, copy);
        static_cast<char*>(HostPtr(a[2]))[copy] = 0;
        return uint32_t(copy);
    }
    return 0u;
}
WIN32_STDCALL(MessageBoxA, 4) {
    LOGW("user32: MessageBoxA('%s' : '%s')", ReadCString(a[2]).c_str(), ReadCString(a[1]).c_str());
    return 1u;  // IDOK
}
WIN32_STDCALL(InvalidateRect, 3) { return 1u; }
WIN32_STDCALL(RedrawWindow, 4) { return 1u; }
WIN32_STDCALL(BeginPaint, 2) { if (a[1]) std::memset(HostPtr(a[1]), 0, 64); return 0x8001u; }
WIN32_STDCALL(EndPaint, 2) { return 1u; }
WIN32_STDCALL(DrawTextA, 5) { return 16u; }
WIN32_STDCALL(DrawTextW, 5) { return 16u; }
WIN32_STDCALL(KillTimer, 2) { return 1u; }
WIN32_STDCALL(RegisterWindowMessageA, 1) { return 0xC100u; }
WIN32_STDCALL(RegisterDeviceNotificationA, 3) { return 0x7100u; }
WIN32_STDCALL(UnregisterDeviceNotification, 1) { return 1u; }
WIN32_STDCALL(SystemParametersInfoA, 4) { return 1u; }
WIN32_STDCALL(ChangeDisplaySettingsA, 2) { return 0u; }
WIN32_STDCALL(EnumDisplaySettingsA, 3) {
    if (a[2] && a[1] == 0xFFFFFFFFu) {
        std::memset(HostPtr(a[2]), 0, 156);
        W16(a[2] + 36, 156);
        W32(a[2] + 104, 32u);
        W32(a[2] + 108, g_win_w);
        W32(a[2] + 112, g_win_h);
        W32(a[2] + 120, 60u);
        return 1u;
    }
    return 0u;
}

WIN32_STDCALL(PostQuitMessage, 1) { g_quit = true; return 0u; }
WIN32_STDCALL(PostMessageA, 4) {
    std::lock_guard<std::mutex> lk(g_msg_lock);
    g_msgs.push_back({a[0], a[1], a[2], a[3]});
    return 1u;
}
WIN32_STDCALL(PostThreadMessageA, 4) { return 1u; }
WIN32_STDCALL(GetQueueStatus, 1) {
    std::lock_guard<std::mutex> lk(g_msg_lock);
    return g_msgs.empty() ? 0u : 0x00010001u;
}
WIN32_STDCALL(PeekMessageA, 5) {
    std::lock_guard<std::mutex> lk(g_msg_lock);
    if (g_msgs.empty()) {
        if (g_quit && a[0]) {
            std::memset(HostPtr(a[0]), 0, 28);
            W32(a[0] + 4, 0x0012u);  // WM_QUIT
            return 1u;
        }
        return 0u;
    }
    Msg m = g_msgs.front();
    if (a[4] & 1u) g_msgs.pop_front();
    if (a[0]) {
        std::memset(HostPtr(a[0]), 0, 28);
        W32(a[0] + 0, m.hwnd);
        W32(a[0] + 4, m.msg);
        W32(a[0] + 8, m.wparam);
        W32(a[0] + 12, m.lparam);
    }
    return 1u;
}
WIN32_STDCALL(GetMessageA, 4) {
    if (impl_PeekMessageA(ctx, a)) {
        return (R32(a[0] + 4) == 0x0012u) ? 0u : 1u;
    }
    return 0u;
}
WIN32_STDCALL(TranslateMessage, 1) { return 0u; }
WIN32_STDCALL(DispatchMessageA, 1) {
    if (a[0] && g_wndproc) {
        return CallGuest(ctx, g_wndproc, {R32(a[0] + 0), R32(a[0] + 4), R32(a[0] + 8), R32(a[0] + 12)});
    }
    return 0u;
}
WIN32_STDCALL(MsgWaitForMultipleObjects, 5) {
    if (std::this_thread::get_id() == g_gui_tid) {
        std::lock_guard<std::mutex> lk(g_msg_lock);
        if (!g_msgs.empty()) return a[0];  // WAIT_OBJECT_0 + nCount (GUI message ready)
    }
    return WaitForMultipleHandles(a[0], a[1], a[2] != 0, a[3]);
}

WIN32_STDCALL(wvsprintfA, 3) {
    std::string fmt = ReadCString(a[1]);
    std::string out = FormatGuestArgs(fmt.c_str(), a[2]);
    if (a[0]) std::strcpy(static_cast<char*>(HostPtr(a[0])), out.c_str());
    return uint32_t(out.size());
}
WIN32_CDECL(wsprintfA) {
    std::string fmt = ReadCString(a[1]);
    std::string out = FormatGuestArgs(fmt.c_str(), ctx.esp + 12u);
    if (a[0]) std::strcpy(static_cast<char*>(HostPtr(a[0])), out.c_str());
    return uint32_t(out.size());
}

void RegisterUserImports() {
#define REG_U(fn) RegisterImport("user32.dll", #fn, thunk_##fn)
    REG_U(RegisterClassA); REG_U(RegisterClassExA); REG_U(CreateWindowExA); REG_U(ShowWindow); REG_U(UpdateWindow);
    REG_U(SetForegroundWindow); REG_U(GetForegroundWindow); REG_U(SetFocus); REG_U(FindWindowA);
    REG_U(IsIconic); REG_U(SetWindowPos); REG_U(MoveWindow); REG_U(AdjustWindowRect); REG_U(AdjustWindowRectEx);
    REG_U(GetWindowRect); REG_U(GetClientRect); REG_U(SetRect); REG_U(DestroyWindow); REG_U(ValidateRect);
    REG_U(ShowCursor); REG_U(LoadCursorA); REG_U(LoadCursorFromFileA); REG_U(SetClassLongA); REG_U(GetIconInfo);
    REG_U(GetDC); REG_U(ReleaseDC); REG_U(GetMenu); REG_U(LoadMenuA); REG_U(GetSubMenu); REG_U(DestroyMenu);
    REG_U(TrackPopupMenuEx); REG_U(LoadAcceleratorsA); REG_U(TranslateAcceleratorA);
    REG_U(GetDlgItem); REG_U(EndDialog); REG_U(EnableWindow); REG_U(DialogBoxParamA); REG_U(SendMessageA);
    REG_U(ClientToScreen); REG_U(ScreenToClient); REG_U(GetCursorPos); REG_U(SetCursorPos);
    REG_U(SetCursor); REG_U(ClipCursor); REG_U(GetKeyState); REG_U(GetSystemMetrics);
    REG_U(DefWindowProcA); REG_U(CallWindowProcA); REG_U(GetWindowLongA); REG_U(SetWindowLongA);
    REG_U(GetClassLongA); REG_U(GetWindowThreadProcessId); REG_U(AttachThreadInput);
    REG_U(LoadIconA); REG_U(LoadStringA); REG_U(MessageBoxA);
    REG_U(InvalidateRect); REG_U(RedrawWindow); REG_U(BeginPaint); REG_U(EndPaint);
    REG_U(DrawTextA); REG_U(DrawTextW); REG_U(KillTimer);
    REG_U(RegisterWindowMessageA); REG_U(RegisterDeviceNotificationA); REG_U(UnregisterDeviceNotification);
    REG_U(SystemParametersInfoA); REG_U(ChangeDisplaySettingsA); REG_U(EnumDisplaySettingsA);
    REG_U(PostQuitMessage); REG_U(PostMessageA); REG_U(PostThreadMessageA); REG_U(GetQueueStatus);
    REG_U(PeekMessageA); REG_U(GetMessageA); REG_U(TranslateMessage); REG_U(DispatchMessageA);
    REG_U(MsgWaitForMultipleObjects); REG_U(wvsprintfA); REG_U(wsprintfA);
#undef REG_U
}

}  // namespace win32
