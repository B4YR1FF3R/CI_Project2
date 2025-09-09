// fuzzy_pedal_analysis_pure.cpp (ชื่อไฟล์)
// ตัววิเคราะห์ความแตกต่างระหว่างตัวที่ 1 และตัวที่ 2
// Run: fuzzy_pedal_analysis_pure NuPJ2Mono.wav NuPJ2MonoOutput.wav (กรณีที่ใช้ workspace/ที่อยู่ เดียวกัน)
// จะรันไฟล์ต้องใส่ที่อยู่ไฟล์เก่า (.wav ที่แปลงเป็นระบบเสียง mono เรียบร้อยแล้ว) และที่อยู่ไฟล์ใหม่ (.wav เช่นกัน)

#include <iostream>
#include <algorithm>
#include <fstream>
#include <vector>
#include <cmath>
#include <complex>
#include <cstdint>
#include <string>
#include "lodepng.h"

using namespace std;

// WAV Header (PCM 16-bit)
struct WavHeader {
    char riff[4];        // "RIFF"
    uint32_t chunkSize;
    char wave[4];        // "WAVE"
    char fmt[4];         // "fmt "
    uint32_t subchunk1Size;
    uint16_t audioFormat;
    uint16_t numChannels;
    uint32_t sampleRate;
    uint32_t byteRate;
    uint16_t blockAlign;
    uint16_t bitsPerSample;
    char data[4];        // "data"
    uint32_t dataSize;
};

// อ่านไฟล์ WAV (PCM 16-bit mono/stereo)
bool readWav(const string& filename, WavHeader& header, vector<int16_t>& samples) {
    ifstream in(filename, ios::binary);
    if (!in) return false;

    in.read(reinterpret_cast<char*>(&header), sizeof(WavHeader));
    if (header.audioFormat != 1 || header.bitsPerSample != 16) {
        cerr << "Only PCM 16-bit WAV supported.\n";
        return false;
    }

    size_t numSamples = header.dataSize / (header.bitsPerSample / 8);
    samples.resize(numSamples);
    in.read(reinterpret_cast<char*>(samples.data()), header.dataSize);

    return true;
}

// Radix-2 Cooley-Tukey FFT
void fft(vector<complex<double>>& a, bool invert) {
    size_t n = a.size();
    if (n == 1) return;

    // bit-reversal permutation
    for (size_t i = 1, j = 0; i < n; i++) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) swap(a[i], a[j]);
    }

    for (size_t len = 2; len <= n; len <<= 1) {
        double ang = 2 * M_PI / len * (invert ? -1 : 1);
        complex<double> wlen(cos(ang), sin(ang));
        for (size_t i = 0; i < n; i += len) {
            complex<double> w(1);
            for (size_t j = 0; j < len / 2; j++) {
                complex<double> u = a[i + j];
                complex<double> v = a[i + j + len / 2] * w;
                a[i + j] = u + v;
                a[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
    }

    if (invert) {
        for (auto& x : a) x /= n;
    }
}

// คำนวณ spectrum magnitude
vector<double> computeSpectrum(const vector<int16_t>& samples, size_t sampleRate, size_t nfft) {
    vector<complex<double>> data(nfft);
    for (size_t i = 0; i < nfft && i < samples.size(); i++) {
        data[i] = complex<double>(samples[i], 0.0);
    }

    fft(data, false);

    vector<double> mag(nfft / 2);
    for (size_t i = 0; i < nfft / 2; i++) {
        mag[i] = abs(data[i]) / (nfft / 2);
    }
    return mag;
}

// บันทึก CSV
void saveCSV(const string& filename, const vector<int16_t>& samples, size_t sampleRate, const vector<double>& spectrum) {
    ofstream out(filename);
    out << "Time(s),Amplitude\n";
    for (size_t i = 0; i < min(samples.size(), (size_t)44100); i++) { // 1 sec
        out << (double)i / sampleRate << "," << samples[i] << "\n";
    }

    out << "\nFrequency(Hz),Magnitude\n";
    for (size_t i = 0; i < spectrum.size(); i++) {
        double freq = (double)i * sampleRate / (2 * spectrum.size());
        out << freq << "," << spectrum[i] << "\n";
    }
    out.close();
}

// ฟังก์ชันใหม่สำหรับบันทึก PNG
void savePNG(const string& filename, const vector<unsigned char>& img, unsigned width, unsigned height) {
    unsigned error = lodepng::encode(filename, img, width, height, LCT_RGB);
    if (error) {
        cerr << "PNG encoder error " << error << ": " << lodepng_error_text(error) << "\n";
    }
}

// ฟังก์ชันวาดกราฟ (PNG)
void drawGraph(const string& filename, const vector<double>& x, const vector<double>& y, int width, int height) {
    vector<unsigned char> img(width * height * 3, 255); // white background

    double xmin = x.front(), xmax = x.back();
    double ymin = *min_element(y.begin(), y.end());
    double ymax = *max_element(y.begin(), y.end());
    if (fabs(ymax - ymin) < 1e-9) ymax = ymin + 1;

    for (size_t i = 1; i < x.size(); i++) {
        int x1 = (int)((x[i-1] - xmin) / (xmax - xmin) * (width - 1));
        int x2 = (int)((x[i]   - xmin) / (xmax - xmin) * (width - 1));
        int y1 = height - 1 - (int)((y[i-1] - ymin) / (ymax - ymin) * (height - 1));
        int y2 = height - 1 - (int)((y[i]   - ymin) / (ymax - ymin) * (height - 1));

        int dx = abs(x2 - x1), dy = abs(y2 - y1);
        int sx = (x1 < x2) ? 1 : -1;
        int sy = (y1 < y2) ? 1 : -1;
        int err = dx - dy;

        while (true) {
            int idx = (y1 * width + x1) * 3;
            if (idx >= 0 && idx < (int)img.size()) {
                img[idx] = 0;
                img[idx+1] = 0;
                img[idx+2] = 0;
            }
            if (x1 == x2 && y1 == y2) break;
            int e2 = 2 * err;
            if (e2 > -dy) { err -= dy; x1 += sx; }
            if (e2 < dx) { err += dx; y1 += sy; }
        }
    }

    // ถ้าชื่อไฟล์ลงท้ายด้วย .png → บันทึก PNG
    if (filename.size() >= 4 && filename.substr(filename.size()-4) == ".png") {
        savePNG(filename, img, width, height);
    } else {
        ofstream out(filename, ios::binary);
        out << "P6\n" << width << " " << height << "\n255\n";
        out.write((char*)img.data(), img.size());
        out.close();
    }
}

int analyzeFile(const string& inputFile, const string& tag) {
    WavHeader header;
    vector<int16_t> samples;
    if (!readWav(inputFile, header, samples)) {
        cerr << "Error reading WAV file: " << inputFile << "\n";
        return 1;
    }

    cout << "[" << tag << "] Sample rate: " << header.sampleRate << "\n";
    cout << "[" << tag << "] Channels: " << header.numChannels << "\n";
    cout << "[" << tag << "] Total samples: " << samples.size() << "\n";

    // Waveform
    vector<double> t, y;
    size_t N = min((size_t)header.sampleRate, samples.size());
    for (size_t i = 0; i < N; i++) {
        t.push_back((double)i / header.sampleRate);
        y.push_back((double)samples[i]);
    }
    drawGraph("waveform_" + tag + ".png", t, y, 800, 400);

    // Spectrum
    size_t nfft = 1;
    while (nfft < samples.size()) nfft <<= 1;
    auto spectrum = computeSpectrum(samples, header.sampleRate, nfft);

    vector<double> freq, mag;
    for (size_t i = 0; i < spectrum.size(); i++) {
        freq.push_back((double)i * header.sampleRate / (2 * spectrum.size()));
        mag.push_back(spectrum[i]);
    }
    drawGraph("spectrum_" + tag + ".png", freq, mag, 800, 400);

    cout << "Saved waveform_" << tag << ".png and spectrum_" << tag << ".png\n";
    return 0;
}

int main(int argc, char* argv[]) {
    if (argc < 3) {
        cerr << "Usage: " << argv[0] << " <original.wav> <output.wav>\n";
        return 1;
    }

    string originalFile = argv[1];
    string outputFile   = argv[2];

    cout << "Analyzing files: " << originalFile << " and " << outputFile << "\n";

    analyzeFile(originalFile, "original");
    analyzeFile(outputFile, "output");

    return 0;
}
