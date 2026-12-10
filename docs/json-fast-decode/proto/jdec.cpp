// JTX2 decoder prototype: section decompression + JSON reconstruction.
// usage: jdec in.jtx [original.json|-] [runs] [out.json|-] [threads]
#include <brotli/decode.h>
#include <lzma.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "fmt17.hpp"

namespace {

enum { T_OBJ, T_ARR, T_STR, T_NUM, T_TRUE, T_FALSE, T_NULL, T_END };
enum { K_BOF, K_LBRACE, K_RBRACE, K_LBRACK, K_RBRACK, K_COLON, K_COMMA, K_KEY, K_STR, K_NUM, K_LIT, K_EOF };
const int kTypeKind[7] = {K_LBRACE, K_LBRACK, K_STR, K_NUM, K_LIT, K_LIT, K_LIT};
enum { NK_INT, NK_DEC, NK_DECN, NK_G17, NK_RAW };
enum { EV_HIT, EV_END, EV_KEYID, EV_MAPKEY };
const int kArrSlots = 4;
const size_t kMapKeys = 24;
// Section order: EV KEYID KEYDICT WSF WSL COLHDR NK NS NRAW STR NUMS.
enum { S_EV, S_KEYID, S_KEYDICT, S_WSF, S_WSL, S_COLHDR, S_NK, S_NS, S_NRAW, S_STR, S_NUMS, S_COUNT };

[[noreturn]] void die(const char* msg) {
  fprintf(stderr, "error: %s\n", msg);
  exit(1);
}

inline uint64_t rd_varint(const uint8_t*& p) {
  uint64_t v = 0;
  int shift = 0;
  for (;;) {
    uint8_t b = *p++;
    v |= uint64_t(b & 0x7f) << shift;
    if (b < 0x80) return v;
    shift += 7;
  }
}

inline int64_t unzz(uint64_t u) { return (u & 1) ? -int64_t((u + 1) >> 1) : int64_t(u >> 1); }

// Open addressing hash map uint64 -> int64.
class HashMap {
 public:
  explicit HashMap(size_t cap_log2 = 16) { Resize(cap_log2); }
  int64_t* Find(uint64_t key) {
    size_t i = Hash(key) & mask_;
    for (;;) {
      Slot& s = slots_[i];
      if (!s.used) return nullptr;
      if (s.key == key) return &s.val;
      i = (i + 1) & mask_;
    }
  }
  int64_t& Insert(uint64_t key, int64_t def) {
    if ((count_ + 1) * 2 > slots_.size()) Grow();
    size_t i = Hash(key) & mask_;
    for (;;) {
      Slot& s = slots_[i];
      if (!s.used) {
        s.used = true;
        s.key = key;
        s.val = def;
        ++count_;
        return s.val;
      }
      if (s.key == key) return s.val;
      i = (i + 1) & mask_;
    }
  }

 private:
  struct Slot {
    uint64_t key;
    int64_t val;
    bool used;
  };
  static size_t Hash(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    return size_t(k);
  }
  void Resize(size_t log2) {
    slots_.assign(size_t(1) << log2, Slot{0, 0, false});
    mask_ = slots_.size() - 1;
    count_ = 0;
  }
  void Grow() {
    std::vector<Slot> old;
    old.swap(slots_);
    size_t log2 = 0;
    while ((size_t(1) << log2) < old.size() * 2) ++log2;
    Resize(log2);
    for (auto& s : old)
      if (s.used) Insert(s.key, s.val);
  }
  std::vector<Slot> slots_;
  size_t mask_ = 0;
  size_t count_ = 0;
};

struct Section {
  std::vector<uint8_t> data;
};

// Decodes one coded piece into out[0, raw_len).
void Decompress(int codec, const uint8_t* props, const uint8_t* in, size_t in_len, size_t raw_len, uint8_t* out) {
  if (codec == 0) {
    if (in_len != raw_len) die("store size");
    memcpy(out, in, raw_len);
  } else if (codec == 1) {
    lzma_options_lzma opt;
    lzma_lzma_preset(&opt, 9 | LZMA_PRESET_EXTREME);
    opt.dict_size = raw_len < 4096 ? 4096 : uint32_t(raw_len);
    opt.lc = props[0];
    opt.lp = props[1];
    opt.pb = props[2];
    lzma_filter filters[2] = {{LZMA_FILTER_LZMA2, &opt}, {LZMA_VLI_UNKNOWN, nullptr}};
    lzma_stream strm = LZMA_STREAM_INIT;
    if (lzma_raw_decoder(&strm, filters) != LZMA_OK) die("lzma init");
    strm.next_in = in;
    strm.avail_in = in_len;
    strm.next_out = out;
    strm.avail_out = raw_len;
    lzma_ret r = lzma_code(&strm, LZMA_FINISH);
    if (r != LZMA_STREAM_END && r != LZMA_OK) die("lzma decode");
    if (strm.total_out != raw_len) die("lzma size");
    lzma_end(&strm);
  } else if (codec == 2) {
    size_t n = raw_len;
    if (BrotliDecoderDecompress(in_len, in, &n, out) != BROTLI_DECODER_RESULT_SUCCESS || n != raw_len)
      die("brotli decode");
  } else {
    die("codec");
  }
}

struct Piece {
  int codec;
  const uint8_t* props;
  const uint8_t* in;
  size_t in_len, raw_len;
  uint8_t* out;
};

// Runs the pieces on `threads` workers, largest first.
void DecompressAll(std::vector<Piece>& pieces, int threads) {
  std::sort(pieces.begin(), pieces.end(), [](const Piece& a, const Piece& b) {
    // LZMA costs far more per output byte than brotli or a copy.
    return a.raw_len * (a.codec == 1 ? 8 : 1) > b.raw_len * (b.codec == 1 ? 8 : 1);
  });
  std::atomic<size_t> next{0};
  auto work = [&]() {
    for (size_t i; (i = next.fetch_add(1)) < pieces.size();) {
      const Piece& q = pieces[i];
      Decompress(q.codec, q.props, q.in, q.in_len, q.raw_len, q.out);
    }
  };
  std::vector<std::thread> pool;
  for (int t = 1; t < threads; ++t) pool.emplace_back(work);
  work();
  for (auto& t : pool) t.join();
}

struct Col {
  int last_t = -1;
  uint8_t exp = 0, delta = 0;
  const uint8_t* str = nullptr;
  const uint8_t* nk = nullptr;
  const uint8_t* ns = nullptr;
  const uint64_t* u = nullptr;
  const uint64_t* r = nullptr;
  int64_t prev = 0;
  // Object key set (when this column is used as an object path).
  std::vector<int32_t> ks;
  // Cached child column ids for array slots 0..4.
  int32_t arr_child[5] = {-1, -1, -1, -1, -1};
};

const double kPow10[] = {1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
                         1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};

class Decoder {
 public:
  Decoder(const std::vector<uint8_t>& blob, int threads) : threads_(threads), blob_(blob) {}

  // Phase A: decompress every section, unpack numbers.
  void Unpack() {
    const uint8_t* p = blob_.data();
    if (memcmp(p, "JTX2", 4) != 0) die("magic");
    p += 4;
    columnar_ = *p++ != 0;
    orig_len_ = rd_varint(p);
    std::vector<Piece> pieces;
    for (int s = 0; s < S_COUNT; ++s) {
      int codec = *p++;
      const uint8_t* props = p;
      if (codec == 1) p += 3;
      size_t raw = rd_varint(p);
      size_t comp = rd_varint(p);
      auto& data = sec_[s].data;
      data.assign(raw + 1, 0);  // + sentinel
      if (codec == 3) {  // split: independently coded pieces
        const uint8_t* q = p;
        size_t n = rd_varint(q), off = 0;
        for (size_t i = 0; i < n; ++i) {
          int c = *q++;
          const uint8_t* pr = q;
          if (c == 1) q += 3;
          size_t r = rd_varint(q), l = rd_varint(q);
          if (off + r > raw) die("split size");
          pieces.push_back({c, pr, q, l, r, data.data() + off});
          q += l;
          off += r;
        }
        if (off != raw || q != p + comp) die("split layout");
      } else {
        pieces.push_back({codec, props, p, comp, raw, data.data()});
      }
      p += comp;
    }
    DecompressAll(pieces, threads_);
    // Column header.
    const uint8_t* h = sec_[S_COLHDR].data.data();
    size_t ncols = rd_varint(h);
    cols_.resize(ncols);
    const uint8_t* str = sec_[S_STR].data.data();
    const uint8_t* nk = sec_[S_NK].data.data();
    const uint8_t* ns = sec_[S_NS].data.data();
    std::vector<std::pair<size_t, size_t>> nums(ncols);
    size_t total_u = 0, total_r = 0;
    for (size_t i = 0; i < ncols; ++i) {
      Col& c = cols_[i];
      c.exp = *h++;
      c.delta = *h++;
      size_t sl = rd_varint(h), kl = rd_varint(h), sl2 = rd_varint(h), nu = rd_varint(h), nr = rd_varint(h);
      c.str = str;
      str += sl;
      c.nk = nk;
      nk += kl;
      c.ns = ns;
      ns += sl2;
      nums[i] = {nu, nr};
      total_u += nu;
      total_r += nr;
    }
    // Numbers.
    allu_.resize(total_u + 1);
    allr_.resize(total_r + 1);
    const uint8_t* q = sec_[S_NUMS].data.data();
    uint64_t* pu = allu_.data();
    uint64_t* pr = allr_.data();
    for (size_t i = 0; i < ncols; ++i) {
      cols_[i].u = pu;
      cols_[i].r = pr;
      for (int k = 0; k < 2; ++k) {
        size_t n = k == 0 ? nums[i].first : nums[i].second;
        if (!n) continue;
        uint64_t* dst = k == 0 ? pu : pr;
        int lay = *q++;
        int w = *q++;
        if (lay == 0) {
          for (size_t j = 0; j < n; ++j) {
            uint64_t v = 0;
            for (int b = 0; b < w; ++b) v = (v << 8) | *q++;
            dst[j] = v;
          }
        } else {
          for (size_t j = 0; j < n; ++j) dst[j] = 0;
          for (int b = 0; b < w; ++b)
            for (size_t j = 0; j < n; ++j) dst[j] = (dst[j] << 8) | *q++;
        }
        if (k == 0) pu += n; else pr += n;
      }
    }
  }

  // Phase B: rebuild JSON text.
  void Rebuild() {
    out_.resize(orig_len_ + 64);
    o_ = reinterpret_cast<char*>(out_.data());
    ev_ = sec_[S_EV].data.data();
    keyid_ = sec_[S_KEYID].data.data();
    keydict_ = sec_[S_KEYDICT].data.data();
    wsf_ = sec_[S_WSF].data.data();
    wsl_ = sec_[S_WSL].data.data();
    nraw_ = sec_[S_NRAW].data.data();
    dstr_ = sec_[S_STR].data.data();
    prev_kind_ = K_BOF;
    depth_ = 0;
    for (auto& w : ws_last_) w = {nullptr, 0};
    uint32_t root = ColId(0xFFFFFFFFu, 0xFFFFFFF0u);
    Elements(root, true);
    out_len_ = o_ - reinterpret_cast<char*>(out_.data());
  }

  const uint8_t* out() const { return out_.data(); }
  size_t out_len() const { return out_len_; }
  size_t orig_len() const { return orig_len_; }

 private:
  uint32_t ColId(uint32_t parent, uint32_t slot) {
    uint64_t key = (uint64_t(parent) << 32) | slot;
    int64_t& v = colmap_.Insert(key, -1);
    if (v < 0) {
      v = next_col_++;
      if (size_t(v) >= cols_.size()) die("column overflow");
    }
    return uint32_t(v);
  }

  inline void Put(char c) { *o_++ = c; }
  inline void Put(const void* p, size_t n) {
    memcpy(o_, p, n);
    o_ += n;
  }

  inline void Ws(int kind) {
    int d = depth_ < 255 ? depth_ : 255;
    auto& slot = ws_last_[(prev_kind_ * 12 + kind) * 256 + d];
    if (*wsf_++) {
      size_t n = rd_varint(wsl_);
      slot = {wsl_, n};
      wsl_ += n;
    }
    if (slot.second) Put(slot.first, slot.second);
    prev_kind_ = kind;
  }

  inline void PutCStr(const uint8_t*& p) {
    size_t n = strlen(reinterpret_cast<const char*>(p));
    Put(p, n);
    p += n + 1;
  }

  void PutInt(int64_t v) {
    auto r = std::to_chars(o_, o_ + 24, v);
    o_ = r.ptr;
  }

  void PutDec(int64_t v, int scale, bool strip) {
    char buf[48];
    uint64_t a = v < 0 ? uint64_t(-(v + 1)) + 1 : uint64_t(v);
    char* e = buf + sizeof(buf);
    char* s = e;
    do {
      *--s = char('0' + a % 10);
      a /= 10;
    } while (a);
    while (e - s < scale + 1) *--s = '0';
    if (v < 0) Put('-');
    size_t ip = (e - s) - scale;
    Put(s, ip);
    if (scale) {
      const char* f = s + ip;
      size_t fl = scale;
      if (strip) {
        while (fl && f[fl - 1] == '0') --fl;
        if (!fl) return;
      }
      Put('.');
      Put(f, fl);
    }
  }

  void Value(uint32_t col, int t) {
    switch (t) {
      case T_OBJ:
        Put('{');
        ++depth_;
        Obj(col);
        break;
      case T_ARR:
        Put('[');
        ++depth_;
        Elements(col, false);
        break;
      case T_STR: {
        Put('"');
        if (columnar_) PutCStr(cols_[col].str); else PutCStr(dstr_);
        Put('"');
        break;
      }
      case T_NUM:
        Number(cols_[col]);
        break;
      case T_TRUE: Put("true", 4); break;
      case T_FALSE: Put("false", 5); break;
      default: Put("null", 4); break;
    }
  }

  void Number(Col& c) {
    int kind = *c.nk++;
    if (kind == NK_RAW) {
      PutCStr(nraw_);
      return;
    }
    int64_t v = unzz(*c.u++);
    if (c.delta) v += c.prev;
    c.prev = v;
    switch (kind) {
      case NK_INT: PutInt(v); break;
      case NK_DECN: PutDec(v, c.exp, true); break;
      case NK_DEC: PutDec(v, *c.ns++, false); break;
      case NK_G17: {
        double base = double(v) / kPow10[c.exp];
        int64_t bits;
        memcpy(&bits, &base, 8);
        bits += unzz(*c.r++);
        double x;
        memcpy(&x, &bits, 8);
        o_ = fmt17::Write(o_, x);  // == printf("%.17g"), see fmt17.hpp
        break;
      }
    }
  }

  void Obj(uint32_t P) {
    int32_t prev = -2;
    bool first = true;
    for (;;) {
      uint64_t skey = (uint64_t(P) << 32) | uint32_t(prev + 3);
      int64_t& succ = succ_.Insert(skey, INT64_MIN);
      int ev = *ev_++;
      int32_t actual;
      if (ev == EV_HIT) {
        actual = int32_t(succ);
      } else if (ev == EV_END) {
        actual = -1;
      } else if (ev == EV_KEYID) {
        actual = int32_t(rd_varint(keyid_));
        if (size_t(actual) == keys_.size()) {
          size_t n = strlen(reinterpret_cast<const char*>(keydict_));
          keys_.push_back({keydict_, n});
          keydict_ += n + 1;
        }
      } else {
        actual = -3;
        ColId(P, 3);  // creates the map-key column in encoder order
      }
      succ = actual;
      if (actual == -1) {
        Ws(K_RBRACE);
        Put('}');
        --depth_;
        return;
      }
      if (!first) {
        Ws(K_COMMA);
        Put(',');
      }
      first = false;
      Ws(K_KEY);
      Put('"');
      uint32_t slot;
      if (actual == -3) {
        uint32_t kc = ColId(P, 3);
        if (columnar_) PutCStr(cols_[kc].str); else PutCStr(dstr_);
        slot = 1;
      } else {
        Put(keys_[actual].first, keys_[actual].second);
        auto& ks = cols_[P].ks;
        bool in = false;
        for (int32_t k : ks)
          if (k == actual) { in = true; break; }
        if (!in && ks.size() <= kMapKeys) {
          ks.push_back(actual);
          in = true;
        }
        slot = in ? uint32_t(actual) * 4 : 1;
      }
      Put('"');
      Ws(K_COLON);
      Put(':');
      uint32_t col = ColId(P, slot);
      Col& cd = cols_[col];
      int tev = *ev_++;
      if (tev) cd.last_t = tev - 1;
      int t = cd.last_t;
      Ws(kTypeKind[t]);
      Value(col, t);
      prev = actual;
    }
  }

  void Elements(uint32_t P, bool root) {
    uint32_t idx = 0;
    for (;;) {
      uint32_t si = idx < kArrSlots ? idx : kArrSlots;
      int32_t& cc = cols_[P].arr_child[si];
      if (cc < 0) cc = int32_t(ColId(P, si * 4 + 2));
      uint32_t col = uint32_t(cc);
      Col& cd = cols_[col];
      int ev = *ev_++;
      int actual = ev == 0 ? cd.last_t : (ev == 1 ? T_END : ev - 2);
      cd.last_t = actual;
      if (actual == T_END) {
        Ws(root ? K_EOF : K_RBRACK);
        if (!root) {
          Put(']');
          --depth_;
        }
        return;
      }
      if (idx > 0 && !root) {
        Ws(K_COMMA);
        Put(',');
      }
      Ws(kTypeKind[actual]);
      Value(col, actual);
      ++idx;
    }
  }

  int threads_ = 1;
  const std::vector<uint8_t>& blob_;
  bool columnar_ = false;
  size_t orig_len_ = 0;
  Section sec_[S_COUNT];
  std::vector<Col> cols_;
  std::vector<uint64_t> allu_, allr_;
  std::vector<uint8_t> out_;
  size_t out_len_ = 0;
  char* o_ = nullptr;
  const uint8_t *ev_, *keyid_, *keydict_, *wsf_, *wsl_, *nraw_, *dstr_;
  int prev_kind_ = K_BOF;
  int depth_ = 0;
  std::pair<const uint8_t*, size_t> ws_last_[12 * 12 * 256];
  std::vector<std::pair<const uint8_t*, size_t>> keys_;
  HashMap colmap_{12};
  HashMap succ_{12};
  int64_t next_col_ = 0;
};

std::vector<uint8_t> ReadFile(const char* fn) {
  FILE* f = fopen(fn, "rb");
  if (!f) die("open");
  std::vector<uint8_t> v;
  uint8_t buf[1 << 16];
  size_t n;
  while ((n = fread(buf, 1, sizeof(buf), f)) > 0) v.insert(v.end(), buf, buf + n);
  fclose(f);
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: jdec in.jtx [orig.json|-] [runs] [out.json|-] [threads]\n");
    return 2;
  }
  auto blob = ReadFile(argv[1]);
  int runs = argc > 3 ? atoi(argv[3]) : 5;
  int threads = argc > 5 ? atoi(argv[5]) : 1;
  double best_a = 1e9, best_b = 1e9, best_t = 1e9;
  size_t out_len = 0;
  std::vector<uint8_t> last;
  for (int r = 0; r < runs; ++r) {
    auto t0 = std::chrono::steady_clock::now();
    Decoder d(blob, threads);
    d.Unpack();
    auto t1 = std::chrono::steady_clock::now();
    d.Rebuild();
    auto t2 = std::chrono::steady_clock::now();
    double a = std::chrono::duration<double>(t1 - t0).count();
    double b = std::chrono::duration<double>(t2 - t1).count();
    best_a = std::min(best_a, a);
    best_b = std::min(best_b, b);
    best_t = std::min(best_t, a + b);
    out_len = d.out_len();
    if (r == runs - 1) last.assign(d.out(), d.out() + d.out_len());
  }
  bool ok = true;
  if (argc > 2 && strcmp(argv[2], "-") != 0) {
    auto orig = ReadFile(argv[2]);
    ok = orig == last;
    if (!ok) {
      size_t i = 0;
      while (i < orig.size() && i < last.size() && orig[i] == last[i]) ++i;
      fprintf(stderr, "MISMATCH at %zu (orig %zu, out %zu)\n", i, orig.size(), last.size());
      size_t s = i > 60 ? i - 60 : 0;
      fprintf(stderr, "orig: %.*s\n", int(std::min<size_t>(120, orig.size() - s)), orig.data() + s);
      fprintf(stderr, "out : %.*s\n", int(std::min<size_t>(120, last.size() - s)), last.data() + s);
    }
  }
  if (argc > 4 && strcmp(argv[4], "-") != 0) {
    FILE* f = fopen(argv[4], "wb");
    fwrite(last.data(), 1, last.size(), f);
    fclose(f);
  }
  printf("%s threads=%d out=%zu unpack=%.4fs rebuild=%.4fs total=%.4fs speed=%.1fMB/s %s\n", argv[1], threads, out_len, best_a, best_b,
         best_t, out_len / best_t / 1e6, ok ? "OK" : "FAIL");
  return ok ? 0 : 1;
}
