#include "engine/lbm/LBMOutput.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace nebula {

std::vector<float> computeVorticity(int nx, int ny, int nz, const std::vector<float>& velocity,
                                    double spacing) {
  const size_t cells = static_cast<size_t>(nx) * ny * nz;
  std::vector<float> vort(cells * 3, 0.0f);
  auto vel = [&](int x, int y, int z, int c) -> float {
    x = std::clamp(x, 0, nx - 1);
    y = std::clamp(y, 0, ny - 1);
    z = std::clamp(z, 0, nz - 1);
    return velocity[(static_cast<size_t>(x) + static_cast<size_t>(nx) * (y + static_cast<size_t>(ny) * z)) * 3 + c];
  };
  const double inv = 1.0 / spacing;
  for(int z = 0; z < nz; ++z)
    for(int y = 0; y < ny; ++y)
      for(int x = 0; x < nx; ++x) {
        // 中心差分 (境界ではクランプにより片側差分相当、係数は中心差分のまま近似)
        const double dudy = (vel(x, y + 1, z, 0) - vel(x, y - 1, z, 0)) * 0.5 * inv;
        const double dudz = (nz > 1) ? (vel(x, y, z + 1, 0) - vel(x, y, z - 1, 0)) * 0.5 * inv : 0.0;
        const double dvdx = (vel(x + 1, y, z, 1) - vel(x - 1, y, z, 1)) * 0.5 * inv;
        const double dvdz = (nz > 1) ? (vel(x, y, z + 1, 1) - vel(x, y, z - 1, 1)) * 0.5 * inv : 0.0;
        const double dwdx = (vel(x + 1, y, z, 2) - vel(x - 1, y, z, 2)) * 0.5 * inv;
        const double dwdy = (vel(x, y + 1, z, 2) - vel(x, y - 1, z, 2)) * 0.5 * inv;
        const size_t idx = static_cast<size_t>(x) + static_cast<size_t>(nx) * (y + static_cast<size_t>(ny) * z);
        vort[idx * 3 + 0] = static_cast<float>(dwdy - dvdz);
        vort[idx * 3 + 1] = static_cast<float>(dudz - dwdx);
        vort[idx * 3 + 2] = static_cast<float>(dvdx - dudy);
      }
  return vort;
}

void writeVTI(const std::string& path, const VtiField& field) {
  const size_t cells = static_cast<size_t>(field.nx) * field.ny * field.nz;
  if(field.density.size() != cells || field.velocity.size() != cells * 3)
    throw std::invalid_argument("writeVTI: field size mismatch");

  struct ArrayDesc {
    std::string name;
    std::string type;
    int components;
    const void* data;
    size_t bytes;
  };
  std::vector<float> vorticity;
  std::vector<float> speed;
  std::vector<ArrayDesc> arrays;
  arrays.push_back({"density", "Float32", 1, field.density.data(), cells * sizeof(float)});
  arrays.push_back({"velocity", "Float32", 3, field.velocity.data(), cells * 3 * sizeof(float)});
  if(field.writeVorticity) {
    vorticity = computeVorticity(field.nx, field.ny, field.nz, field.velocity, field.spacing);
    arrays.push_back({"vorticity", "Float32", 3, vorticity.data(), cells * 3 * sizeof(float)});
  }
  if(field.writeSpeed) {
    speed.resize(cells);
    for(size_t i = 0; i < cells; ++i) {
      const float ux = field.velocity[i * 3], uy = field.velocity[i * 3 + 1], uz = field.velocity[i * 3 + 2];
      speed[i] = std::sqrt(ux * ux + uy * uy + uz * uz);
    }
    arrays.push_back({"speed", "Float32", 1, speed.data(), cells * sizeof(float)});
  }
  if(field.solidMask.size() == cells)
    arrays.push_back({"solid_mask", "UInt8", 1, field.solidMask.data(), cells});

  std::ofstream out(path, std::ios::binary);
  if(!out) throw std::runtime_error("writeVTI: cannot open " + path);
  out << "<?xml version=\"1.0\"?>\n";
  out << "<VTKFile type=\"ImageData\" version=\"0.1\" byte_order=\"LittleEndian\" "
         "header_type=\"UInt64\">\n";
  out << "<ImageData WholeExtent=\"0 " << (field.nx - 1) << " 0 " << (field.ny - 1) << " 0 "
      << (field.nz - 1) << "\" Origin=\"" << field.origin[0] << " " << field.origin[1] << " "
      << field.origin[2] << "\" Spacing=\"" << field.spacing << " " << field.spacing << " "
      << field.spacing << "\">\n";
  out << "<Piece Extent=\"0 " << (field.nx - 1) << " 0 " << (field.ny - 1) << " 0 "
      << (field.nz - 1) << "\">\n<PointData Scalars=\"density\" Vectors=\"velocity\">\n";
  size_t offset = 0;
  for(const auto& a : arrays) {
    out << "<DataArray type=\"" << a.type << "\" Name=\"" << a.name
        << "\" NumberOfComponents=\"" << a.components << "\" format=\"appended\" offset=\""
        << offset << "\"/>\n";
    offset += sizeof(uint64_t) + a.bytes;
  }
  out << "</PointData>\n<CellData>\n</CellData>\n</Piece>\n</ImageData>\n";
  out << "<AppendedData encoding=\"raw\">\n_";
  for(const auto& a : arrays) {
    const uint64_t nbytes = a.bytes;
    out.write(reinterpret_cast<const char*>(&nbytes), sizeof(nbytes));
    out.write(reinterpret_cast<const char*>(a.data), static_cast<std::streamsize>(a.bytes));
  }
  out << "\n</AppendedData>\n</VTKFile>\n";
  if(!out) throw std::runtime_error("writeVTI: write failed for " + path);
}

LBMStatsCsvWriter::LBMStatsCsvWriter(const std::string& path, bool append) : path_(path) {
  std::ofstream out(path, append ? std::ios::app : std::ios::trunc);
  if(!out) throw std::runtime_error("LBMStatsCsvWriter: cannot open " + path);
  if(!append) {
    out << "step,time,mass,mean_density,kinetic_energy,max_speed,momentum_x,momentum_y,"
           "momentum_z,solid_force_x,solid_force_y,solid_force_z\n";
    headerWritten_ = true;
  }
}

void LBMStatsCsvWriter::writeRow(const LBMStats& stats, double time,
                              const std::array<double, 3>* solidForce) {
  std::ofstream out(path_, std::ios::app);
  if(!out) throw std::runtime_error("LBMStatsCsvWriter: cannot open " + path_);
  out.precision(10);
  out << stats.step << "," << time << "," << stats.mass << "," << stats.meanDensity << ","
      << stats.kineticEnergy << "," << stats.maxSpeed << "," << stats.momentum[0] << ","
      << stats.momentum[1] << "," << stats.momentum[2];
  if(solidForce) out << "," << (*solidForce)[0] << "," << (*solidForce)[1] << "," << (*solidForce)[2];
  else out << ",,,";
  out << "\n";
}

void LBMStatsCsvWriter::flush() {}

namespace {
// PNG 用 CRC32 (IEEE) と Adler32。圧縮は stored block のみで外部依存なし。
uint32_t pngCrc32(const uint8_t* data, size_t bytes) {
  uint32_t crc = 0xffffffffu;
  for(size_t i = 0; i < bytes; ++i) {
    crc ^= data[i];
    for(int k = 0; k < 8; ++k)
      crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
  }
  return crc ^ 0xffffffffu;
}
uint32_t pngAdler32(const uint8_t* data, size_t bytes) {
  uint32_t a = 1, b = 0;
  for(size_t i = 0; i < bytes; ++i) {
    a = (a + data[i]) % 65521u;
    b = (b + a) % 65521u;
  }
  return (b << 16) | a;
}
} // namespace

void writePNG(const std::string& path, int width, int height,
              const std::vector<uint8_t>& rgba) {
  if(width <= 0 || height <= 0 ||
     rgba.size() != static_cast<size_t>(width) * height * 4)
    throw std::invalid_argument("writePNG: size mismatch");
  std::ofstream out(path, std::ios::binary);
  if(!out) throw std::runtime_error("writePNG: cannot open " + path);
  auto writeRaw = [&](const void* data, size_t bytes) {
    out.write(reinterpret_cast<const char*>(data),
              static_cast<std::streamsize>(bytes));
    if(!out) throw std::runtime_error("writePNG: write failed for " + path);
  };
  auto writeU32BE = [&](uint32_t v) {
    const uint8_t b[4] = {static_cast<uint8_t>(v >> 24),
                          static_cast<uint8_t>(v >> 16),
                          static_cast<uint8_t>(v >> 8),
                          static_cast<uint8_t>(v)};
    writeRaw(b, 4);
  };
  auto writeChunk = [&](const char type[4], const std::vector<uint8_t>& data) {
    writeU32BE(static_cast<uint32_t>(data.size()));
    std::vector<uint8_t> crcData(type, type + 4);
    crcData.insert(crcData.end(), data.begin(), data.end());
    writeRaw(type, 4);
    if(!data.empty()) writeRaw(data.data(), data.size());
    writeU32BE(pngCrc32(crcData.data(), crcData.size()));
  };

  const uint8_t signature[8] = {137, 80, 78, 71, 13, 10, 26, 10};
  writeRaw(signature, 8);
  std::vector<uint8_t> ihdr;
  auto pushU32BE = [&](uint32_t v) {
    ihdr.push_back(static_cast<uint8_t>(v >> 24));
    ihdr.push_back(static_cast<uint8_t>(v >> 16));
    ihdr.push_back(static_cast<uint8_t>(v >> 8));
    ihdr.push_back(static_cast<uint8_t>(v));
  };
  pushU32BE(static_cast<uint32_t>(width));
  pushU32BE(static_cast<uint32_t>(height));
  ihdr.insert(ihdr.end(), {8, 6, 0, 0, 0}); // 8bit RGBA
  writeChunk("IHDR", ihdr);

  // 各行に filter byte 0 を付け、zlib (stored block 列) に包む
  std::vector<uint8_t> raw;
  raw.reserve(static_cast<size_t>(height) * (1 + static_cast<size_t>(width) * 4));
  for(int y = 0; y < height; ++y) {
    raw.push_back(0);
    const uint8_t* row = &rgba[static_cast<size_t>(y) * width * 4];
    raw.insert(raw.end(), row, row + static_cast<size_t>(width) * 4);
  }
  std::vector<uint8_t> idat = {0x78, 0x01}; // zlib header (無圧縮)
  for(size_t off = 0; off < raw.size();) {
    const size_t n = std::min<size_t>(65535, raw.size() - off);
    const bool last = (off + n == raw.size());
    idat.push_back(last ? 1 : 0);
    idat.push_back(static_cast<uint8_t>(n & 0xff));
    idat.push_back(static_cast<uint8_t>((n >> 8) & 0xff));
    const uint16_t nlen = static_cast<uint16_t>(~static_cast<uint16_t>(n));
    idat.push_back(static_cast<uint8_t>(nlen & 0xff));
    idat.push_back(static_cast<uint8_t>((nlen >> 8) & 0xff));
    idat.insert(idat.end(), raw.begin() + static_cast<std::ptrdiff_t>(off),
                raw.begin() + static_cast<std::ptrdiff_t>(off + n));
    off += n;
  }
  const uint32_t adler = pngAdler32(raw.data(), raw.size());
  idat.push_back(static_cast<uint8_t>(adler >> 24));
  idat.push_back(static_cast<uint8_t>(adler >> 16));
  idat.push_back(static_cast<uint8_t>(adler >> 8));
  idat.push_back(static_cast<uint8_t>(adler));
  writeChunk("IDAT", idat);
  writeChunk("IEND", {});
}

} // namespace nebula
