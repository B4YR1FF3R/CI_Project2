// fuzzy_pedal.cpp (ชื่อไฟล์)
// Fuzzy Adaptive Tone & Loudness Pedal (Mamdani)
// การควบคุมระดับเสียงและโทนเสียงของเอฟเฟกต์กีตาร์ (Guitar Effects Pedal)
// Compile: g++ -O3 -std=c++17 fuzzy_pedal.cpp -o fuzzy_pedal -lm
// Run: fuzzy_pedal.exe "C:\Users\USER\OneDrive\Desktop\FunkyPedal\NuPJ2Mono.wav" "C:\Users\USER\OneDrive\Desktop\FunkyPedal\NuPJ2MonoOutput.wav"
// จะรันไฟล์ต้องใส่ที่อยู่ไฟล์เก่า (.wav ที่แปลงเป็นระบบเสียง mono เรียบร้อยแล้ว) และที่อยู่ไฟล์ใหม่ (.wav เช่นกัน)

#include <bits/stdc++.h>
using namespace std;

/* ---------- Simple WAV IO (PCM 16) ---------- */
struct WavData {
    int sampleRate;
    int16_t *samples;
    size_t numSamples;
};
bool read_wav_mono_16(const string &path, WavData &out) {
    ifstream f(path, ios::binary);
    if(!f) return false;
    char riff[4]; f.read(riff,4);
    if(strncmp(riff,"RIFF",4)!=0) return false;
    f.seekg(22); // num channels
    uint16_t channels; f.read((char*)&channels,2);
    f.seekg(24); // sample rate
    uint32_t sr; f.read((char*)&sr,4);
    f.seekg(34);
    uint16_t bits; f.read((char*)&bits,2);
    // find "data" chunk
    f.seekg(12);
    char chunk[4];
    uint32_t chunkSize;
    uint32_t dataPos=0;
    while(f.read(chunk,4)) {
        f.read((char*)&chunkSize,4);
        if(strncmp(chunk,"data",4)==0) { dataPos = (uint32_t)f.tellg(); break; }
        f.seekg(chunkSize, ios::cur);
    }
    if(!dataPos) return false;
    size_t bytes = chunkSize;
    size_t samples = bytes / (bits/8) / channels;
    vector<int16_t> buf;
    buf.resize(samples);
    // if channels>1, read interleaved and pick first channel (mono downmix simple)
    f.seekg(dataPos);
    for(size_t i=0;i<samples;i++){
        int32_t s=0;
        if(bits==16){
            int16_t v;
            f.read((char*)&v,2);
            s = v;
            if(channels==2){
                int16_t v2; f.read((char*)&v2,2);
                (void)v2;
            }
            buf[i]=int16_t(s);
        } else {
            // unsupported
            return false;
        }
    }
    // allocate and copy
    out.sampleRate = (int)sr;
    out.numSamples = samples;
    out.samples = (int16_t*)malloc(samples * sizeof(int16_t));
    memcpy(out.samples, buf.data(), samples*sizeof(int16_t));
    return true;
}
bool write_wav_mono_16(const string &path, const WavData &in) {
    ofstream f(path, ios::binary);
    if(!f) return false;
    uint32_t subchunk2 = in.numSamples * 2;
    uint32_t chunkSize = 36 + subchunk2;
    // RIFF header
    f.write("RIFF",4);
    f.write((char*)&chunkSize,4);
    f.write("WAVE",4);
    // fmt
    f.write("fmt ",4);
    uint32_t subchunk1 = 16;
    f.write((char*)&subchunk1,4);
    uint16_t audioFormat = 1;
    f.write((char*)&audioFormat,2);
    uint16_t numChannels = 1;
    f.write((char*)&numChannels,2);
    uint32_t sr = in.sampleRate;
    f.write((char*)&sr,4);
    uint32_t byteRate = in.sampleRate * numChannels * 2;
    f.write((char*)&byteRate,4);
    uint16_t blockAlign = numChannels * 2;
    f.write((char*)&blockAlign,2);
    uint16_t bitsPerSample = 16;
    f.write((char*)&bitsPerSample,2);
    // data
    f.write("data",4);
    f.write((char*)&subchunk2,4);
    f.write((char*)in.samples, in.numSamples*2);
    return true;
}

/* ---------- FFT (Cooley-Tukey, iterative) ---------- */
struct C { double r,i; C(double _r=0,double _i=0):r(_r),i(_i){} };
C operator+(const C&a,const C&b){return C(a.r+b.r,a.i+b.i);}
C operator-(const C&a,const C&b){return C(a.r-b.r,a.i-b.i);}
C operator*(const C&a,const C&b){return C(a.r*b.r - a.i*b.i, a.r*b.i + a.i*b.r);}

void fft(vector<C> &a, bool invert){
    int n = a.size();
    for(int i=1,j=0;i<n;i++){
        int bit = n>>1;
        for(;j&bit;bit>>=1) j^=bit;
        j^=bit;
        if(i<j) swap(a[i], a[j]);
    }
    for(int len=2; len<=n; len<<=1){
        double ang = 2*M_PI/len*(invert?-1:1);
        C wlen(cos(ang), sin(ang));
        for(int i=0;i<n;i+=len){
            C w(1,0);
            for(int j=0;j<len/2;j++){
                C u = a[i+j];
                C v = a[i+j+len/2] * w;
                a[i+j] = u+v;
                a[i+j+len/2] = u-v;
                w = w * wlen;
            }
        }
    }
    if(invert){
        for(int i=0;i<n;i++){ a[i].r/=n; a[i].i/=n; }
    }
}

/* ---------- Window function ---------- */
void hann_window(vector<double>& w){
    int N = w.size();
    for(int n=0;n<N;n++) w[n] = 0.5 * (1 - cos(2*M_PI*n/(N-1)));
}

/* ---------- Fuzzy helpers ---------- */
double tri(double x, double a, double b, double c){
    if(x<=a || x>=c) return 0.0;
    if(x==b) return 1.0;
    if(x < b) return (x - a)/(b - a);
    return (c - x)/(c - b);
}
double trapez(double x, double a, double b, double c, double d){
    if(x<=a || x>=d) return 0.0;
    if(x>=b && x<=c) return 1.0;
    if(x>a && x<b) return (x-a)/(b-a);
    return (d-x)/(d-c);
}

/* ---------- Biquad shelf (for hi-shelf) ---------- */
struct Biquad {
    double a0,a1,a2,b0,b1,b2;
    double z1=0,z2=0;
    void set_highshelf(double fs, double fc, double gainDB, double q=0.7071){
        double A = pow(10.0, gainDB/40.0);
        double w0 = 2*M_PI*fc/fs;
        double alpha = sin(w0)/(2*q);
        double cosw0 = cos(w0);
        double b0_ =    A*((A+1) + (A-1)*cosw0 + 2*sqrt(A)*alpha);
        double b1_ = -2*A*((A-1) + (A+1)*cosw0);
        double b2_ =    A*((A+1) + (A-1)*cosw0 - 2*sqrt(A)*alpha);
        double a0_ =       ((A+1) - (A-1)*cosw0 + 2*sqrt(A)*alpha);
        double a1_ =  2*((A-1) - (A+1)*cosw0);
        double a2_ =       ((A+1) - (A-1)*cosw0 - 2*sqrt(A)*alpha);
        b0 = b0_/a0_; b1 = b1_/a0_; b2 = b2_/a0_;
        a0 = 1.0; a1 = a1_/a0_; a2 = a2_/a0_;
    }
    double process(double x){
        double y = b0*x + b1*z1 + b2*z2 - a1*z1 - a2*z2;
        z2 = z1; z1 = y;
        return y;
    }
    void reset(){ z1 = z2 = 0; }
};

/* ---------- Fuzzy system (Mamdani) ---------- */
/*
Inputs (normalized 0..1):
- rms_n : 0..1
- centroid_n : 0..1

Output domains:
- hiShelf dB in [-4, +4]
- outGain dB in [-6, +6]
We define fuzzy sets:
Input RMS: Low / Mid / High
Input Centroid: Dark / Neutral / Bright
Output hiShelf: -4 (Cut) / 0 / +4 (Boost)
Output outGain: -6 / 0 / +6
Rules: manually crafted 9 rules (all combinations)
*/
struct Rule {
    // fuzzy labels index: 0..2 for each input
    int rmsLabel, centLabel;
    // output consequents as crisp values (we will apply Mamdani using triangular membership on outputs)
    double hiShelf_dB; // target center for consequent
    double outGain_dB;
};
double eval_rms_label(double x, int label){
    // label 0=Low,1=Mid,2=High
    if(label==0) return trapez(x, -0.2, 0.0, 0.15, 0.35); // Low
    if(label==1) return tri(x, 0.2, 0.5, 0.8); // Mid
    return trapez(x, 0.6, 0.75, 1.0, 1.2); // High
}
double eval_cent_label(double x, int label){
    // label 0=Dark,1=Neutral,2=Bright (centroid normalized)
    if(label==0) return trapez(x, -0.2, 0.0, 0.15, 0.35);
    if(label==1) return tri(x, 0.2, 0.5, 0.8);
    return trapez(x, 0.6, 0.75, 1.0, 1.2);
}

vector<Rule> make_rules(){
    vector<Rule> R;
    // idea: if Dark -> boost hi-shelf + if RMS low -> boost output
    for(int r=0;r<3;r++){
        for(int c=0;c<3;c++){
            Rule rule;
            rule.rmsLabel = r; rule.centLabel = c;
            // hiShelf logic:
            // cent: Dark->+boost, Bright->cut, Neutral->0
            double hi = 0;
            if(c==0) hi = +3.0; // Dark -> add brightness
            if(c==1) hi = 0.0;
            if(c==2) hi = -2.5; // Bright -> reduce highs a bit
            // rms: low -> boost output and maybe tiny hi-shelf boost; high->cut output
            double outG = 0;
            if(r==0) outG = +4.0;
            if(r==1) outG = 0.0;
            if(r==2) outG = -5.0;
            // combine mild effect of RMS on hiShelf
            if(r==0) hi += 0.8;
            if(r==2) hi -= 0.8;
            rule.hiShelf_dB = hi;
            rule.outGain_dB = outG;
            R.push_back(rule);
        }
    }
    return R;
}

// Mamdani defuzzify by sampling output space (centroid)
double mamdani_defuzz_single(const vector<pair<double,double>>& aggregated, double outMin, double outMax, int steps=201){
    // aggregated: vector of (x, mu) representing aggregated membership function sampled? But we'll build by rules
    // Here aggregated holds pairs (x, mu) where mu is membership at that x; but we will instead call with custom build
    double num=0, den=0;
    double step = (outMax - outMin)/(steps-1);
    for(int i=0;i<steps;i++){
        double x = outMin + i*step;
        double mu = 0;
        // aggregated supplied as sample points; but for simplicity assume it gives membership per x
        // (this function isn't used that way in this code path; we will build aggregated manually below)
        // to keep API consistent, just use aggregated if provided
        // find closest
        if(!aggregated.empty()){
            // linear search for closest x
            double bestMu = 0;
            for(auto &p: aggregated){
                if(fabs(p.first - x) < 1e-9) { bestMu = p.second; break; }
            }
            mu = bestMu;
        }
        num += x * mu;
        den += mu;
    }
    return (den==0)? (outMin+outMax)/2.0 : (num/den);
}

// We'll implement defuzz over all rules: for each rule compute ruleStrength = min(input memberships)
// for the consequent (a triangular membership centered at the consequent value), implication with min,
// aggregate by max, then centroid.
double defuzz_mamdani_rules(double outMin, double outMax, const vector<Rule>& rules, double ruleStrengths[], bool isHiShelf){
    int steps = 401;
    double step = (outMax - outMin)/(steps-1);
    double num=0, den=0;
    for(int i=0;i<steps;i++){
        double x = outMin + i*step;
        double aggregatedMu = 0.0;
        for(size_t r=0;r<rules.size();r++){
            double strength = ruleStrengths[r];
            if(strength<=0) continue;
            // consequent triangular membership: center at rules[r].hiShelf_dB or outGain_dB
            double center = isHiShelf ? rules[r].hiShelf_dB : rules[r].outGain_dB;
            double width = isHiShelf ? 3.0 : 4.0; // spread
            double mu = tri(x, center - width, center, center + width);
            double implied = min(strength, mu); // Mamdani implication (min)
            aggregatedMu = max(aggregatedMu, implied); // aggregation by max
        }
        num += x * aggregatedMu;
        den += aggregatedMu;
    }
    return (den==0)? ((outMin+outMax)/2.0) : (num/den);
}

/* ---------- Processing pipeline ---------- */
int main(int argc, char** argv){
    if(argc<3){
        cout<<"Usage: "<<argv[0]<<" input_mono_16.wav output.wav\n";
        return 1;
    }
    string inpath = argv[1], outpath = argv[2];
    WavData in;
    if(!read_wav_mono_16(inpath, in)) { cerr<<"Failed to read WAV\n"; return 1; }
    int fs = in.sampleRate;
    size_t N = in.numSamples;
    cout<<"SR="<<fs<<" samples="<<N<<"\n";

    // parameters
    int frame = 1024;
    int hop = frame/2;
    vector<double> win(frame);
    hann_window(win);

    // prepare rules
    auto rules = make_rules();

    // output buffer (float normalized)
    vector<float> outbuf(N, 0.0f);

    // biquad hi-shelf
    Biquad shelf; shelf.reset();
    double shelfFc = 3000.0; // shelf corner freq in Hz

    // smoothing filters (one-pole) for hiShelf and outGain (in linear domain for gains)
    double tau_ms = 50.0; // smoothing time const
    double tau = tau_ms / 1000.0;
    double alpha = 1.0 - exp(- (double)hop / (fs * tau) );

    double prev_hi = 0.0; // dB
    double prev_out = 0.0; // dB

    // process frames
    vector<double> xframe(frame);
    vector<C> X(frame);
    vector<double> mags(frame/2+1);
    size_t readPos = 0;
    while(readPos + frame <= N){
        // fill frame
        for(int i=0;i<frame;i++){
            double s = (double)in.samples[readPos + i] / 32768.0;
            xframe[i] = s * win[i];
            X[i] = C(xframe[i], 0.0);
        }
        // FFT
        fft(X, false);
        // compute magnitude spectrum and centroid
        double sumMag = 1e-12;
        double centroid_num = 0.0;
        for(int k=0;k<=frame/2;k++){
            double mag = sqrt(X[k].r*X[k].r + X[k].i*X[k].i);
            mags[k]=mag;
            double freq = (double)k * fs / frame;
            sumMag += mag;
            centroid_num += freq * mag;
        }
        double centroid = (sumMag>1e-12) ? (centroid_num / sumMag) : 0.0;
        // normalize centroid to 0..1 using expected range ~ 0..6000 Hz
        double centroid_n = centroid / 6000.0;
        centroid_n = min(1.0, max(0.0, centroid_n));
        // compute RMS (over frame, unwindowed original frame for level estimation)
        double sumSq = 0.0;
        for(int i=0;i<frame;i++){
            double s = (double)in.samples[readPos + i] / 32768.0;
            sumSq += s*s;
        }
        double rms = sqrt(sumSq / frame);
        // normalize RMS: expected guitar DI peaks maybe up to 0.6..1.0; clamp 0..1
        double rms_n = min(1.0, max(0.0, rms/0.8));

        // evaluate rule strengths
        vector<double> strengths;
        strengths.resize(rules.size());
        for(size_t ri=0; ri<rules.size(); ++ri){
            double a = eval_rms_label(rms_n, rules[ri].rmsLabel);
            double b = eval_cent_label(centroid_n, rules[ri].centLabel);
            strengths[ri] = min(a,b);
        }
        // defuzzify Mamdani for hiShelf and outGain
        vector<double> strArr(rules.size());
        for(size_t i=0;i<rules.size();i++) strArr[i]=strengths[i];
        // defuzz: we need a C-style array of strengths:
        // (just reuse vector pointer)
        double hi_dB = defuzz_mamdani_rules(-4.0, +4.0, rules, strengths.data(), true);
        double out_dB = defuzz_mamdani_rules(-6.0, +6.0, rules, strengths.data(), false);

        // smoothing (simple one-pole on dB values)
        double smoothed_hi = prev_hi + alpha * (hi_dB - prev_hi);
        double smoothed_out = prev_out + alpha * (out_dB - prev_out);
        prev_hi = smoothed_hi; prev_out = smoothed_out;

        // update shelf coefficients using smoothed_hi
        shelf.set_highshelf((double)fs, shelfFc, smoothed_hi);
        shelf.reset(); // reset internal state each frame to reduce artifacts? (tradeoff)
        // Apply frame processing: apply shelf and output gain
        double outGainLin = pow(10.0, smoothed_out/20.0);
        for(int i=0;i<frame;i++){
            // read original sample (not windowed)
            double s = (double)in.samples[readPos + i] / 32768.0;
            double y = shelf.process(s); // apply shelf
            y *= outGainLin;
            // write to output buffer with overlap-add (hop)
            size_t idx = readPos + i;
            if(idx < N) outbuf[idx] += (float)y;
        }

        readPos += hop;
    }

    // clip & convert to int16
    vector<int16_t> outInt(N);
    for(size_t i=0;i<N;i++){
        double v = outbuf[i];
        // simple limiter to avoid overflow
        if(v > 0.999) v = 0.999;
        if(v < -0.999) v = -0.999;
        outInt[i] = (int16_t)lround(v * 32767.0);
    }
    WavData out;
    out.sampleRate = fs;
    out.numSamples = N;
    out.samples = (int16_t*)malloc(N * sizeof(int16_t));
    memcpy(out.samples, outInt.data(), N * sizeof(int16_t));
    if(!write_wav_mono_16(outpath, out)) cerr<<"Failed to write WAV\n";
    else cout<<"Wrote "<<outpath<<"\n";

    free(in.samples); free(out.samples);
    return 0;
}
