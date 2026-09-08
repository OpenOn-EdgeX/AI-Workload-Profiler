// Minimal JSON reader for the tracer's own output.
//
// Integers stay int64_t and never pass through double: CUPTI timestamps are
// ~1.79e18, and a double's 53-bit mantissa tops out near 9e15, so parsing them
// as numbers would silently round every timestamp in the trace to the nearest
// few hundred nanoseconds. That is the one thing a hand-rolled parser here has
// to get right that a general-purpose one often does not.
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace gj {

struct Value;
using Array = std::vector<Value>;
using Object = std::map<std::string, Value>;

struct Value {
  enum Type { NUL, BOOL, INT, REAL, STR, ARR, OBJ } type = NUL;
  bool b = false;
  int64_t i = 0;
  double d = 0;
  std::string s;
  std::shared_ptr<Array> arr;
  std::shared_ptr<Object> obj;

  bool isNull() const { return type == NUL; }
  int64_t asInt(int64_t dflt = 0) const {
    return type == INT ? i : (type == REAL ? (int64_t)d : dflt);
  }
  double asReal(double dflt = 0) const {
    return type == REAL ? d : (type == INT ? (double)i : dflt);
  }
  // Two forms on purpose: the no-argument one returns a reference that
  // outlives the call, so `const std::string& x = v.asStr()` is safe. The
  // defaulted one binds to whatever the caller passed, which dangles if that
  // was a temporary -- use it only inside a full expression.
  const std::string& asStr() const {
    static const std::string kEmpty;
    return type == STR ? s : kEmpty;
  }
  const std::string& asStr(const std::string& dflt) const {
    return type == STR ? s : dflt;
  }
  // object lookup; returns a shared null for a missing key so callers can chain
  const Value& operator[](const std::string& k) const {
    static const Value kNull;
    if (type != OBJ || !obj) return kNull;
    auto it = obj->find(k);
    return it == obj->end() ? kNull : it->second;
  }
  const Array& items() const {
    static const Array kEmpty;
    return (type == ARR && arr) ? *arr : kEmpty;
  }
};

class Parser {
 public:
  explicit Parser(const char* p, const char* end) : p_(p), end_(end) {}

  bool parse(Value& out) {
    ws();
    return value(out);
  }
  const char* pos() const { return p_; }

 private:
  const char* p_;
  const char* end_;

  void ws() {
    while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) p_++;
  }
  bool lit(const char* s, size_t n) {
    if ((size_t)(end_ - p_) < n || memcmp(p_, s, n) != 0) return false;
    p_ += n;
    return true;
  }

  bool value(Value& v) {
    if (p_ >= end_) return false;
    switch (*p_) {
      case '{': return object(v);
      case '[': return array(v);
      case '"': v.type = Value::STR; return str(v.s);
      case 't': v.type = Value::BOOL; v.b = true; return lit("true", 4);
      case 'f': v.type = Value::BOOL; v.b = false; return lit("false", 5);
      case 'n': v.type = Value::NUL; return lit("null", 4);
      default: return number(v);
    }
  }

  bool number(Value& v) {
    const char* start = p_;
    if (p_ < end_ && (*p_ == '-' || *p_ == '+')) p_++;
    bool real = false;
    while (p_ < end_) {
      char c = *p_;
      if (c >= '0' && c <= '9') { p_++; continue; }
      if (c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-') {
        real = true; p_++; continue;
      }
      break;
    }
    if (p_ == start) return false;
    std::string t(start, p_ - start);
    if (real) {
      v.type = Value::REAL;
      v.d = strtod(t.c_str(), nullptr);
    } else {
      v.type = Value::INT;
      v.i = strtoll(t.c_str(), nullptr, 10);
    }
    return true;
  }

  bool str(std::string& out) {
    if (p_ >= end_ || *p_ != '"') return false;
    p_++;
    out.clear();
    while (p_ < end_ && *p_ != '"') {
      char c = *p_++;
      if (c != '\\') { out.push_back(c); continue; }
      if (p_ >= end_) return false;
      char e = *p_++;
      switch (e) {
        case 'n': out.push_back('\n'); break;
        case 't': out.push_back('\t'); break;
        case 'r': out.push_back('\r'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'u': {
          if (end_ - p_ < 4) return false;
          unsigned cp = (unsigned)strtoul(std::string(p_, 4).c_str(), nullptr, 16);
          p_ += 4;
          // the tracer only escapes control characters, so the BMP path is enough
          if (cp < 0x80) out.push_back((char)cp);
          else if (cp < 0x800) {
            out.push_back((char)(0xC0 | (cp >> 6)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
          } else {
            out.push_back((char)(0xE0 | (cp >> 12)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
          }
          break;
        }
        default: out.push_back(e);
      }
    }
    if (p_ >= end_) return false;
    p_++;  // closing quote
    return true;
  }

  bool array(Value& v) {
    v.type = Value::ARR;
    v.arr = std::make_shared<Array>();
    p_++;  // [
    ws();
    if (p_ < end_ && *p_ == ']') { p_++; return true; }
    while (p_ < end_) {
      Value e;
      ws();
      if (!value(e)) return false;
      v.arr->push_back(std::move(e));
      ws();
      if (p_ < end_ && *p_ == ',') { p_++; continue; }
      if (p_ < end_ && *p_ == ']') { p_++; return true; }
      return false;
    }
    return false;
  }

  bool object(Value& v) {
    v.type = Value::OBJ;
    v.obj = std::make_shared<Object>();
    p_++;  // {
    ws();
    if (p_ < end_ && *p_ == '}') { p_++; return true; }
    while (p_ < end_) {
      ws();
      std::string k;
      if (!str(k)) return false;
      ws();
      if (p_ >= end_ || *p_ != ':') return false;
      p_++;
      ws();
      Value e;
      if (!value(e)) return false;
      (*v.obj)[k] = std::move(e);
      ws();
      if (p_ < end_ && *p_ == ',') { p_++; continue; }
      if (p_ < end_ && *p_ == '}') { p_++; return true; }
      return false;
    }
    return false;
  }
};

inline bool parse(const std::string& text, Value& out) {
  Parser p(text.data(), text.data() + text.size());
  return p.parse(out);
}

}  // namespace gj
