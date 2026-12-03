#pragma once
#if defined(_MSC_VER) && !defined(__clang__)
#define __builtin_expect(value, expected) (value)
#define strdup _strdup
#endif
