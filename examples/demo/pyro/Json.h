#pragma once
// demo_pyro の shot 定義を読むための最小 JSON パーサ (依存を増やさないため自前)。// 行コメントも許す。
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Json {
  enum Type { Null, Bool, Number, String, Array, Object } type = Null;
  bool b     = false;
  double num = 0.0;
  std::string str;
  std::vector<Json> arr;
  std::map<std::string, Json> obj;

  bool has(const std::string& k) const { return obj.count(k) != 0; }
  const Json& operator[](const std::string& k) const {
    static const Json empty;
    auto it = obj.find(k);
    return it == obj.end() ? empty : it->second;
  }
  double number(const std::string& k, double def) const {
    const Json& v = (*this)[k];
    return v.type == Number ? v.num : (v.type == Bool ? double(v.b) : def);
  }
  std::string text(const std::string& k, const std::string& def) const { return (*this)[k].type == String ? (*this)[k].str : def; }

  static Json parse(const std::string& s) {
    size_t p = 0;
    Json v   = value(s, p);
    skip(s, p);
    if(p != s.size()) throw std::runtime_error("JSON: trailing characters at offset " + std::to_string(p));
    return v;
  }
  static Json load(const std::string& path) {
    std::ifstream f(path);
    if(!f) throw std::runtime_error("cannot open " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return parse(ss.str());
  }
  std::string dump() const {
    switch(type) {
      case Null: return "null";
      case Bool: return b ? "true" : "false";
      case Number: {
        std::ostringstream o;
        o.precision(9);
        o << num;
        return o.str();
      }
      case String: {
        std::string o = "\"";
        for(char c : str) {
          if(c == '"' || c == '\\') o += '\\';
          if(c == '\n') o += "\\n";
          else o += c;
        }
        return o + "\"";
      }
      case Array: {
        std::string o = "[";
        for(size_t i = 0; i < arr.size(); i++) o += (i ? "," : "") + arr[i].dump();
        return o + "]";
      }
      default: {
        std::string o = "{";
        bool first    = true;
        for(const auto& [k, v] : obj) {
          o += std::string(first ? "" : ",") + "\"" + k + "\":" + v.dump();
          first = false;
        }
        return o + "}";
      }
    }
  }

private:
  static void skip(const std::string& s, size_t& p) {
    while(p < s.size()) {
      if(std::isspace(static_cast<unsigned char>(s[p]))) p++;
      else if(s.compare(p, 2, "//") == 0) {
        while(p < s.size() && s[p] != '\n') p++;
      } else
        break;
    }
  }
  static void expect(const std::string& s, size_t& p, char c) {
    skip(s, p);
    if(p >= s.size() || s[p] != c) throw std::runtime_error(std::string("JSON: expected '") + c + "' at offset " + std::to_string(p));
    p++;
  }
  static Json value(const std::string& s, size_t& p) {
    skip(s, p);
    if(p >= s.size()) throw std::runtime_error("JSON: unexpected end");
    Json v;
    const char c = s[p];
    if(c == '{') {
      v.type = Object;
      p++;
      for(skip(s, p); p < s.size() && s[p] != '}'; skip(s, p)) {
        const Json k = value(s, p);
        expect(s, p, ':');
        v.obj[k.str] = value(s, p);
        skip(s, p);
        if(p < s.size() && s[p] == ',') p++;
      }
      expect(s, p, '}');
    } else if(c == '[') {
      v.type = Array;
      p++;
      for(skip(s, p); p < s.size() && s[p] != ']'; skip(s, p)) {
        v.arr.push_back(value(s, p));
        skip(s, p);
        if(p < s.size() && s[p] == ',') p++;
      }
      expect(s, p, ']');
    } else if(c == '"') {
      v.type = String;
      for(p++; p < s.size() && s[p] != '"'; p++) {
        if(s[p] == '\\' && p + 1 < s.size()) {
          p++;
          v.str += s[p] == 'n' ? '\n' : s[p];
        } else
          v.str += s[p];
      }
      expect(s, p, '"');
    } else if(s.compare(p, 4, "true") == 0) {
      v.type = Bool, v.b = true, p += 4;
    } else if(s.compare(p, 5, "false") == 0) {
      v.type = Bool, p += 5;
    } else if(s.compare(p, 4, "null") == 0) {
      p += 4;
    } else {
      char* end = nullptr;
      v.type    = Number;
      v.num     = std::strtod(s.c_str() + p, &end);
      if(end == s.c_str() + p) throw std::runtime_error("JSON: bad value at offset " + std::to_string(p));
      p = size_t(end - s.c_str());
    }
    return v;
  }
};
