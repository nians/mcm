// Exact printf("%.17g") for doubles via 128-bit integer arithmetic.
//
// The 17 significant digits D = round(|x| * 10^(16-k)) are computed exactly
// as (M * 10^(16-k)) >> s with round-half-even, where |x| = M * 2^-s.
// Covers 1e-6 <= |x| < 1e17 (the range JSON coordinates and measurements
// live in); everything else falls back to std::to_chars, which is required to
// match printf. Returns the end of the written text.
#pragma once
#include <charconv>
#include <cstdint>
#include <cstring>

namespace fmt17 {

inline const uint64_t* Pow10Table() {
  static const uint64_t t[20] = {1ull,
                                 10ull,
                                 100ull,
                                 1000ull,
                                 10000ull,
                                 100000ull,
                                 1000000ull,
                                 10000000ull,
                                 100000000ull,
                                 1000000000ull,
                                 10000000000ull,
                                 100000000000ull,
                                 1000000000000ull,
                                 10000000000000ull,
                                 100000000000000ull,
                                 1000000000000000ull,
                                 10000000000000000ull,
                                 100000000000000000ull,
                                 1000000000000000000ull,
                                 10000000000000000000ull};
  return t;
}

// round(M * 10^p / 2^s), ties to even; p in [0, 22], s in [1, 127].
inline bool ScaledRound(uint64_t M, int p, int s, uint64_t* out) {
  const uint64_t* P10 = Pow10Table();
  unsigned __int128 prod;
  if (p <= 19) {
    prod = (unsigned __int128)M * P10[p];
  } else {
    prod = (unsigned __int128)M * P10[19];
    prod *= P10[p - 19];  // M < 2^53, 10^22 < 2^74: fits in 127 bits
  }
  if (s <= 0 || s >= 127) return false;
  unsigned __int128 q = prod >> s;
  unsigned __int128 rem = prod - (q << s);
  unsigned __int128 half = (unsigned __int128)1 << (s - 1);
  if (rem > half || (rem == half && (q & 1))) ++q;
  if (q >> 64) return false;
  *out = uint64_t(q);
  return true;
}

inline void Put8(char* o, uint32_t v) {  // exactly 8 digits, v < 10^8
  static const char kPairs[] =
      "00010203040506070809101112131415161718192021222324252627282930313233343536373839"
      "40414243444546474849505152535455565758596061626364656667686970717273747576777879"
      "8081828384858687888990919293949596979899";
  const uint32_t hi = v / 10000, lo = v % 10000;
  memcpy(o + 0, kPairs + 2 * (hi / 100), 2);
  memcpy(o + 2, kPairs + 2 * (hi % 100), 2);
  memcpy(o + 4, kPairs + 2 * (lo / 100), 2);
  memcpy(o + 6, kPairs + 2 * (lo % 100), 2);
}

inline char* Fallback(char* o, double x) {
  return std::to_chars(o, o + 40, x, std::chars_format::general, 17).ptr;
}

inline char* Write(char* o, double x) {
  uint64_t bits;
  memcpy(&bits, &x, 8);
  const bool neg = bits >> 63;
  const int be = int((bits >> 52) & 0x7ff);
  uint64_t M = bits & ((1ull << 52) - 1);
  if (be == 0 || be == 0x7ff) return Fallback(o, x);  // zero, subnormal, inf, nan
  M |= 1ull << 52;
  const int s = 1075 - be;  // |x| = M * 2^-s
  const double a = neg ? -x : x;
  if (!(a >= 1e-6 && a < 1e17) || s <= 0) return Fallback(o, x);
  // Estimate the decimal exponent k = floor(log10(a)) from the binary one.
  int k = int(((be - 1023) * 1233) >> 12);  // floor(e2 * log10(2)), may be one too small
  {
    static const double kP10[] = {1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0,  1e1,  1e2,  1e3,
                                  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11, 1e12, 1e13,
                                  1e14, 1e15, 1e16, 1e17, 1e18};
    if (k >= -7 && k <= 16 && a >= kP10[k + 7]) ++k;  // a hint only; the loop below is exact
  }
  uint64_t D = 0;
  const uint64_t* P10 = Pow10Table();
  for (int iter = 0; iter < 3; ++iter) {
    const int p = 16 - k;
    if (p < 0 || p > 22) return Fallback(o, x);
    if (!ScaledRound(M, p, s, &D)) return Fallback(o, x);
    if (D < P10[16]) {
      --k;
      continue;
    }
    if (D >= P10[17]) {
      if (D == P10[17]) {  // rounding carried into an extra digit
        D = P10[16];
        ++k;
        break;
      }
      ++k;
      continue;
    }
    break;
  }
  if (D < P10[16] || D >= P10[17]) return Fallback(o, x);
  // 17 digits as 1 + 8 + 8 using 32-bit arithmetic and a two-digit table.
  char dig[17];
  const uint32_t top = uint32_t(D / 10000000000000000ull);
  const uint64_t rest = D - top * 10000000000000000ull;
  dig[0] = char('0' + top);
  Put8(dig + 1, uint32_t(rest / 100000000));
  Put8(dig + 9, uint32_t(rest % 100000000));
  int nd = 17;
  while (nd > 1 && dig[nd - 1] == '0') --nd;
  if (neg) *o++ = '-';
  if (k >= -4 && k < 17) {
    if (k >= 0) {
      const int ip = k + 1;
      if (nd <= ip) {
        memcpy(o, dig, ip);  // trailing digits of the integer part are zeros
        o += ip;
      } else {
        memcpy(o, dig, ip);
        o += ip;
        *o++ = '.';
        memcpy(o, dig + ip, nd - ip);
        o += nd - ip;
      }
    } else {
      *o++ = '0';
      *o++ = '.';
      for (int i = 0; i < -k - 1; ++i) *o++ = '0';
      memcpy(o, dig, nd);
      o += nd;
    }
    return o;
  }
  return Fallback(o - (neg ? 1 : 0), x);  // exponent notation: rare in JSON
}

}  // namespace fmt17
