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

} // namespace nebula
