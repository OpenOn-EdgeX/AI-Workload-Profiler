// gpuperf progress-point API (COZ-style). Include this header and mark each
// unit of useful work; the macro is a no-op unless the app runs under
// `gpuperf record` with GPUPERF_COZ set (the weak symbol binds to
// libgpuperf.so at load time).
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

void gpuperf_progress(const char* name) __attribute__((weak));

/* Timestamped named event (CUPTI clock) — request boundaries etc.
   Pairs "req:<id>:B[:label]" / "req:<id>:E" power `gpuperf requests`. */
void gpuperf_mark(const char* name) __attribute__((weak));

#ifdef __cplusplus
}
#endif

#define GPUPERF_PROGRESS(name)                    \
  do {                                            \
    if (&gpuperf_progress) gpuperf_progress(name); \
  } while (0)

#define GPUPERF_MARK(name)               \
  do {                                   \
    if (&gpuperf_mark) gpuperf_mark(name); \
  } while (0)
