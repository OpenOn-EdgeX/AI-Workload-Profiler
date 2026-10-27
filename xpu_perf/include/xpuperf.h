// xpuperf progress-point API (COZ-style). Include this header and mark each
// unit of useful work; the macro is a no-op unless the app runs under
// `xpuperf record` with XPUPERF_COZ set (the weak symbol binds to
// libxpuperf.so at load time).
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

void xpuperf_progress(const char* name) __attribute__((weak));

/* Timestamped named event (CUPTI clock) — request boundaries etc.
   Pairs "req:<id>:B[:label]" / "req:<id>:E" power `xpuperf requests`. */
void xpuperf_mark(const char* name) __attribute__((weak));

#ifdef __cplusplus
}
#endif

#define XPUPERF_PROGRESS(name)                    \
  do {                                            \
    if (&xpuperf_progress) xpuperf_progress(name); \
  } while (0)

#define XPUPERF_MARK(name)               \
  do {                                   \
    if (&xpuperf_mark) xpuperf_mark(name); \
  } while (0)
