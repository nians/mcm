// Checks fmt17::Write against std::to_chars(general, 17) and times both.
// usage: fmt17_test [file.json ...]   (numbers are taken from the files and
// from random doubles)
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "fmt17.hpp"

static std::vector<double> NumbersFromFile(const char* fn) {
  std::vector<double> v;
  FILE* f = fopen(fn, "rb");
  if (!f) return v;
  std::string s;
  char buf[1 << 16];
  size_t n;
  while ((n = fread(buf, 1, sizeof(buf), f)) > 0) s.append(buf, n);
  fclose(f);
  for (size_t i = 0; i < s.size();) {
    char c = s[i];
    if (c == '"') {  // skip strings
      for (++i; i < s.size() && s[i] != '"'; ++i)
        if (s[i] == '\\') ++i;
      ++i;
    } else if (c == '-' || (c >= '0' && c <= '9')) {
      char* end;
      double d = strtod(s.c_str() + i, &end);
      v.push_back(d);
      i = end - s.c_str();
    } else {
      ++i;
    }
  }
  return v;
}

int main(int argc, char** argv) {
  std::vector<double> xs;
  for (int i = 1; i < argc; ++i) {
    auto v = NumbersFromFile(argv[i]);
    xs.insert(xs.end(), v.begin(), v.end());
  }
  size_t from_files = xs.size();
  std::mt19937_64 rng(12345);
  std::uniform_real_distribution<double> lg(-7, 18);
  for (int i = 0; i < 2000000; ++i) {
    double m = std::pow(10.0, lg(rng));
    xs.push_back((rng() & 1) ? -m : m);
  }
  for (int i = 0; i < 2000000; ++i) {  // arbitrary bit patterns (fallback paths)
    uint64_t b = rng();
    double d;
    memcpy(&d, &b, 8);
    if (d == d) xs.push_back(d);
  }
  size_t bad = 0;
  char a[64], b[64];
  for (double x : xs) {
    char* ea = fmt17::Write(a, x);
    char* eb = std::to_chars(b, b + 64, x, std::chars_format::general, 17).ptr;
    if (ea - a != eb - b || memcmp(a, b, ea - a) != 0) {
      if (bad < 10) fprintf(stderr, "mismatch: %.*s vs %.*s\n", int(ea - a), a, int(eb - b), b);
      ++bad;
    }
  }
  printf("checked %zu doubles (%zu from files): %zu mismatches\n", xs.size(), from_files, bad);
  if (from_files) {
    std::vector<char> out(from_files * 32);
    for (int variant = 0; variant < 2; ++variant) {
      double best = 1e9;
      for (int r = 0; r < 5; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        char* o = out.data();
        for (size_t i = 0; i < from_files; ++i)
          o = variant ? std::to_chars(o, o + 32, xs[i], std::chars_format::general, 17).ptr
                      : fmt17::Write(o, xs[i]);
        auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, std::chrono::duration<double>(t1 - t0).count());
        if (out[0] == 1) puts("");  // keep the loop alive
      }
      printf("%-22s %.1f ns/number\n", variant ? "to_chars(general,17)" : "fmt17::Write", best * 1e9 / from_files);
    }
  }
  return bad ? 1 : 0;
}
