// GNM Studio. In-process Windows x64 Alembic export with a private read-back check.
// Build with tools/build_alembic.py. Upstream notices are next to this file.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <Alembic/AbcGeom/All.h>
#include <Alembic/AbcCoreOgawa/All.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <vector>

namespace {
namespace abc = Alembic::Abc;
namespace core = Alembic::AbcCoreAbstract;
namespace geo = Alembic::AbcGeom;
namespace ogawa = Alembic::AbcCoreOgawa;
static_assert(sizeof(abc::V3f) == 3 * sizeof(float), "expected xyz float32 triples");

constexpr int maxSamples = 600000;
constexpr int maxVertices = 2000000;
constexpr int maxFaces = 4000000;
thread_local char problem[640] = {};

void remember(const char *what) noexcept {
    std::snprintf(problem, sizeof(problem), "%s", what);
}

void require(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

// The SDK finalises an Ogawa archive during destruction, including seeks and
// writes. An exception on disk-full must not escape from a C++ destructor.
// Latch the first Win32 error, absorb any remaining I/O, and report it to
// Python on the next sample or when the file is closed.
class Sink final : public std::streambuf {
    HANDLE handle = INVALID_HANDLE_VALUE;
    DWORD error = 0;
    int64_t pos = 0;
    void failed() noexcept {
        if (!error) {
            error = GetLastError();
            if (!error) error = ERROR_WRITE_FAULT;
        }
    }

protected:
    std::streamsize xsputn(const char *s, std::streamsize count) override {
        std::streamsize offset = 0;
        while (!error && offset < count) {
            const DWORD chunk = static_cast<DWORD>(std::min<std::streamsize>(count-offset, 1 << 24));
            DWORD written = 0;
            if (!WriteFile(handle, s+offset, chunk, &written, nullptr) || !written) failed();
            offset += written;
        }
        pos += count;
        return count;
    }
    int_type overflow(int_type value) override {
        if (!traits_type::eq_int_type(value, traits_type::eof())) {
            const char byte = traits_type::to_char_type(value);
            xsputn(&byte, 1);
        }
        return traits_type::not_eof(value);
    }
    pos_type seekpos(pos_type where, std::ios_base::openmode) override {
        LARGE_INTEGER goal;
        goal.QuadPart = static_cast<off_type>(where);
        if (!error && goal.QuadPart != pos && !SetFilePointerEx(handle, goal, nullptr, FILE_BEGIN)) failed();
        pos = goal.QuadPart;
        return where;
    }
    pos_type seekoff(off_type delta, std::ios_base::seekdir way, std::ios_base::openmode mode) override {
        // Ogawa uses absolute positions plus tellp() for its output stream.
        if (way == std::ios_base::end && !error) {
            LARGE_INTEGER size{};
            if (!GetFileSizeEx(handle, &size)) failed();
            delta += size.QuadPart;
        } else if (way == std::ios_base::cur) {
            delta += pos;
        }
        return seekpos(pos_type(delta), mode);
    }

public:
    explicit Sink(const wchar_t *path) {
        handle = CreateFileW(path, GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_NEW,
                             FILE_ATTRIBUTE_NORMAL, nullptr);
        if (handle == INVALID_HANDLE_VALUE) {
            failed();
            check();
        }
    }
    ~Sink() override {
        if (handle != INVALID_HANDLE_VALUE) CloseHandle(handle);
    }
    void check() const {
        if (error) throw std::runtime_error("Windows file I/O error " + std::to_string(error));
    }
    void finish() {
        if (!error && !FlushFileBuffers(handle)) failed();
        if (!CloseHandle(handle)) failed();
        handle = INVALID_HANDLE_VALUE;
        check();
    }
};

void checkSizes(int n, int vertices, int faces) {
    require(n > 0 && n <= maxSamples && vertices > 0 && vertices <= maxVertices &&
            faces > 0 && faces <= maxFaces, "geometry or sample count out of range");
}

struct Writer {
    // The stream and sink outlive the archive and all properties.
    Sink sink;
    std::ostream stream;
    abc::OArchive archive;
    geo::OXform root;
    geo::OPolyMesh mesh;
    std::vector<int32_t> counts, indices;
    std::vector<abc::V3f> positions;
    int total;
    int frame = 0;

    Writer(const wchar_t *path, int n, int vertices, int faces, const int32_t *triangles,
           double fps, const double *times)
        : sink(path), stream(&sink), counts(faces, 3), indices(triangles, triangles+3*faces),
          positions(vertices), total(n) {
        require(std::isfinite(fps) && fps > 0 && fps <= 10000, "invalid frame rate");
        for (auto i : indices) require(i >= 0 && i < vertices, "invalid face index");
        core::MetaData md;
        md.set(abc::kApplicationNameKey, "GNM Studio");
        md.set(abc::kUserDescriptionKey, "GNM Head, metres, Y up");
        std::ostringstream rate;
        rate.imbue(std::locale::classic());
        rate << std::setprecision(17) << fps;
        md.set(abc::kDCCFPSKey, rate.str());
        archive = abc::OArchive(ogawa::WriteArchive()(&stream, md));
        uint32_t timeIndex;
        if (times) {
            for (int i=0; i<n; ++i) {
                require(std::isfinite(times[i]) && (i==0 ? times[i]==0 : times[i]>times[i-1]),
                        "invalid sample times");
            }
            const core::TimeSamplingType acyclic(core::TimeSamplingType::kAcyclic);
            timeIndex = archive.addTimeSampling(core::TimeSampling(
                acyclic, std::vector<double>(times, times+n)));
        } else {
            timeIndex = archive.addTimeSampling(core::TimeSampling(1.0/fps, 0.0));
        }
        root = geo::OXform(archive.getTop(), "GNMHead");
        root.getSchema().set(geo::XformSample());
        mesh = geo::OPolyMesh(root, "GNMHeadShape", timeIndex);
        sink.check();
    }

    void push(const float *xyz) {
        require(frame < total, "too many Alembic samples");
        if (!xyz) {
            require(frame > 0, "the first sample must have positions");
            mesh.getSchema().setFromPrevious();
        } else {
            std::memcpy(positions.data(), xyz, positions.size() * sizeof(abc::V3f));
            const abc::P3fArraySample coords(positions.data(), positions.size());
            if (!frame) {
                mesh.getSchema().set(geo::OPolyMeshSchema::Sample(
                    coords, abc::Int32ArraySample(indices), abc::Int32ArraySample(counts)));
            } else {
                mesh.getSchema().set(geo::OPolyMeshSchema::Sample(coords));
            }
        }
        ++frame;
        sink.check();
    }

    void finish() {
        require(frame == total, "incomplete Alembic animation");
        mesh.reset();
        root.reset();
        archive.reset();
        sink.finish();
    }
};

// Internal verification of the freshly written file only. The UI does not
// expose a general-purpose Alembic importer. Never copy into a Python buffer
// before verifying the stored type, vertex count and supplied capacity.
struct Reader {
    abc::IArchive archive;
    geo::IXform root;
    geo::IPolyMesh mesh;
    int total, vertices;

    Reader(const char *path, int n, int nv, int nf, const int32_t *triangles)
        : archive(ogawa::ReadArchive(1, false), path), root(archive.getTop(), "GNMHead"),
          mesh(root, "GNMHeadShape"), total(n), vertices(nv) {
        const auto &schema = mesh.getSchema();
        require(schema.getNumSamples() == static_cast<size_t>(n), "unexpected number of samples");
        const auto first = schema.getValue();
        const auto counts = first.getFaceCounts();
        const auto indices = first.getFaceIndices();
        require(counts && indices && counts->size()==static_cast<size_t>(nf) &&
                indices->size()==static_cast<size_t>(nf)*3, "unexpected topology size");
        for (int i=0; i<nf; ++i) require((*counts)[i]==3, "non-triangle face");
        require(!std::memcmp(indices->get(), triangles, nf*3*sizeof(int32_t)), "unexpected face indices");
    }

    void read(int index, int capacity, double *time, float *xyz) {
        require(index>=0 && index<total && capacity==vertices, "invalid sample index or buffer size");
        const auto &schema = mesh.getSchema();
        *time = schema.getTimeSampling()->getSampleTime(index);
        const auto positions = schema.getPositionsProperty().getValue(
            abc::ISampleSelector(static_cast<abc::index_t>(index)));
        require(positions && positions->size()==static_cast<size_t>(vertices), "unexpected vertex count");
        std::memcpy(xyz, positions->get(), vertices*sizeof(abc::V3f));
    }
};
}  // namespace

#define GNM_EXPORT extern "C" __declspec(dllexport)
#define GNM_CATCH(value) \
    catch (const std::exception &e) { remember(e.what()); return value; } \
    catch (...) { remember("unexpected Alembic error"); return value; }

GNM_EXPORT int gnm_abc_abi() noexcept { return 1; }
GNM_EXPORT const char *gnm_abc_error() noexcept { return problem; }

GNM_EXPORT void *gnm_abc_create(const wchar_t *path, int n, int nv, int nf, const int32_t *indices,
                                double fps, const double *times) noexcept {
    try {
        checkSizes(n, nv, nf);
        require(path && indices, "null arguments");
        return new Writer(path, n, nv, nf, indices, fps, times);
    } GNM_CATCH(nullptr)
}
GNM_EXPORT int gnm_abc_write(void *ptr, const float *xyz) noexcept {
    try {
        require(ptr, "writer was closed");
        static_cast<Writer *>(ptr)->push(xyz);
        return 1;
    } GNM_CATCH(0)
}
GNM_EXPORT int gnm_abc_finish(void *ptr) noexcept {
    try {
        std::unique_ptr<Writer> writer(static_cast<Writer *>(ptr));
        require(ptr, "writer was closed");
        writer->finish();
        return 1;
    } GNM_CATCH(0)
}
GNM_EXPORT void gnm_abc_cancel(void *ptr) noexcept { delete static_cast<Writer *>(ptr); }

GNM_EXPORT void *gnm_abc_reopen(const char *path, int n, int nv, int nf, const int32_t *indices) noexcept {
    try {
        checkSizes(n, nv, nf);
        require(path && indices, "null arguments");
        return new Reader(path, n, nv, nf, indices);
    } GNM_CATCH(nullptr)
}
GNM_EXPORT int gnm_abc_read(void *ptr, int index, int capacity, double *time, float *xyz) noexcept {
    try {
        require(ptr && xyz && time, "invalid read arguments");
        static_cast<Reader *>(ptr)->read(index, capacity, time, xyz);
        return 1;
    } GNM_CATCH(0)
}
GNM_EXPORT void gnm_abc_close(void *ptr) noexcept { delete static_cast<Reader *>(ptr); }
