//
//  MelSpectrogram.swift
//  Orchestra
//
//  Replicates preprocess.py's compute_mel() using Accelerate.
//  Pipeline: pad → frame → Hann window → FFT → mel filterbank
//            → power_to_db(ref=max) → normalize → bilinear resize
//

import Accelerate

final class MelSpectrogramComputer {

    // ── Audio / spectrogram constants (must match config.py) ──────────────────
    private let sampleRate: Int  = 22050
    private let nFFT: Int        = 1024
    private let hopLength: Int   = 512
    private let nMels: Int       = 128
    private let melSize: Int     = 128
    private let fMin: Float      = 27.5
    private let fMax: Float      = 8000.0

    // ── Pre-computed tables ───────────────────────────────────────────────────
    private let hannWindow: [Float]            // length nFFT
    private let filterbank: [Float]            // [nMels × nFFTBins], row-major
    private let nFFTBins: Int                  // = nFFT/2 + 1 = 513

    // ── vDSP FFT ──────────────────────────────────────────────────────────────
    private let fftSetup: FFTSetup
    private let log2n: vDSP_Length

    // ── Init ──────────────────────────────────────────────────────────────────

    init() {
        nFFTBins = nFFT / 2 + 1
        log2n    = vDSP_Length(log2(Double(nFFT)))   // = 10

        fftSetup = vDSP_create_fftsetup(log2n, FFTRadix(kFFTRadix2))!

        // Periodic (denormalized) Hann window — matches librosa default
        hannWindow = vDSP.window(ofType: Float.self,
                                 usingSequence: .hanningDenormalized,
                                 count: nFFT,
                                 isHalfWindow: false)

        filterbank = MelSpectrogramComputer.buildFilterbank(
            sampleRate: 22050, nFFT: 1024, nMels: 128,
            fMin: 27.5, fMax: 8000.0, nFFTBins: 513
        )
    }

    deinit { vDSP_destroy_fftsetup(fftSetup) }

    // ── Public ────────────────────────────────────────────────────────────────

    /// Returns [melSize × melSize] Float32 row-major array (rows = mel bins, cols = time).
    /// Input must be exactly `sampleRate` samples (22050) of mono Float32 at 22050 Hz.
    func compute(samples: [Float]) -> [Float] {
        let powerSpec = stftPower(samples: samples)   // [nFrames][nFFTBins]
        let melSpec   = applyFilterbank(powerSpec)    // [nMels][nFrames]
        let melDB     = powerToDb(melSpec)            // [-80, 0] dB
        let melNorm   = normalizeDB(melDB)            // [-1, 1]
        return bilinearResize(melNorm,
                              fromRows: nMels,
                              fromCols: melSpec[0].count)  // → [melSize × melSize]
    }

    // ── STFT power spectrogram ────────────────────────────────────────────────

    private func stftPower(samples: [Float]) -> [[Float]] {
        // librosa center=True: pad nFFT/2 zeros at both ends
        let pad = nFFT / 2   // 512
        var padded = [Float](repeating: 0, count: pad)
            + samples
            + [Float](repeating: 0, count: pad)
        // padded.count = 512 + 22050 + 512 = 23074
        // nFrames = floor((23074 - 1024) / 512) + 1 = 44

        let nFrames = (padded.count - nFFT) / hopLength + 1
        var result  = [[Float]](repeating: [Float](repeating: 0, count: nFFTBins),
                                count: nFrames)

        // Workspace for split-complex FFT
        var realBuf = [Float](repeating: 0, count: nFFT / 2)
        var imagBuf = [Float](repeating: 0, count: nFFT / 2)

        for frameIdx in 0..<nFrames {
            let start = frameIdx * hopLength

            // Apply Hann window
            var windowed = [Float](repeating: 0, count: nFFT)
            vDSP_vmul(Array(padded[start..<start + nFFT]), 1,
                      hannWindow, 1,
                      &windowed, 1,
                      vDSP_Length(nFFT))

            // Pack real signal into split-complex format (interleaved → split)
            realBuf.withUnsafeMutableBufferPointer { rp in
                imagBuf.withUnsafeMutableBufferPointer { ip in
                    var splitC = DSPSplitComplex(realp: rp.baseAddress!,
                                                 imagp: ip.baseAddress!)
                    windowed.withUnsafeBytes { raw in
                        vDSP_ctoz(raw.bindMemory(to: DSPComplex.self).baseAddress!, 2,
                                  &splitC, 1,
                                  vDSP_Length(nFFT / 2))
                    }

                    // In-place real-to-complex FFT (forward)
                    vDSP_fft_zrip(fftSetup, &splitC, 1, log2n, FFTDirection(FFT_FORWARD))

                    // Unpack power spectrum:
                    //   vDSP_fft_zrip packs DC into realp[0] and Nyquist into imagp[0].
                    //   For bins 1..(N/2-1): real=rp[k], imag=ip[k].
                    //   Power = real² + imag²  (4× the true DFT power due to vDSP convention,
                    //   but the factor cancels in power_to_db with ref=max — do NOT compensate).
                    result[frameIdx][0]          = rp[0] * rp[0]           // DC
                    result[frameIdx][nFFTBins-1] = ip[0] * ip[0]           // Nyquist
                    for k in 1..<(nFFTBins - 1) {
                        let r = rp[k], i = ip[k]
                        result[frameIdx][k] = r * r + i * i
                    }
                }
            }
        }
        return result   // [nFrames][nFFTBins]
    }

    // ── Apply mel filterbank ──────────────────────────────────────────────────

    private func applyFilterbank(_ powerSpec: [[Float]]) -> [[Float]] {
        // powerSpec: [nFrames][nFFTBins]
        // filterbank: [nMels × nFFTBins] row-major → use BLAS sgemm
        let nFrames = powerSpec.count

        // Flatten powerSpec to [nFFTBins × nFrames] column-major for BLAS
        var P = [Float](repeating: 0, count: nFFTBins * nFrames)
        for f in 0..<nFrames {
            for b in 0..<nFFTBins {
                P[b * nFrames + f] = powerSpec[f][b]
            }
        }

        // mel = filterbank [nMels × nFFTBins] × P_col [nFFTBins × nFrames]
        //     = [nMels × nFrames]
        var mel = [Float](repeating: 0, count: nMels * nFrames)
        cblas_sgemm(CblasRowMajor,
                    CblasNoTrans, CblasNoTrans,
                    Int32(nMels), Int32(nFrames), Int32(nFFTBins),
                    1.0,
                    filterbank, Int32(nFFTBins),
                    P, Int32(nFrames),
                    0.0,
                    &mel, Int32(nFrames))

        // Convert flat [nMels × nFrames] → [[Float]] for downstream
        var out = [[Float]](repeating: [Float](repeating: 0, count: nFrames), count: nMels)
        for m in 0..<nMels {
            out[m] = Array(mel[m * nFrames..<(m + 1) * nFrames])
        }
        return out   // [nMels][nFrames]
    }

    // ── power_to_db(ref=np.max) ───────────────────────────────────────────────

    private func powerToDb(_ melSpec: [[Float]]) -> [[Float]] {
        // Find global max
        var globalMax: Float = 1e-10
        for row in melSpec {
            if let rowMax = row.max(), rowMax > globalMax { globalMax = rowMax }
        }
        let refDB = 10.0 * log10(globalMax)

        let nFrames = melSpec[0].count
        var out = [[Float]](repeating: [Float](repeating: 0, count: nFrames), count: nMels)
        for m in 0..<nMels {
            for f in 0..<nFrames {
                let db = 10.0 * log10(max(melSpec[m][f], 1e-10)) - refDB
                out[m][f] = max(db, -80.0)   // top_db = 80
            }
        }
        return out   // [-80, 0]
    }

    // ── Normalize [-80,0] dB → [-1,1] ────────────────────────────────────────

    private func normalizeDB(_ melDB: [[Float]]) -> [[Float]] {
        // mel_norm = mel_db / 40.0 + 1.0   (matches preprocess.py line 46)
        return melDB.map { row in row.map { $0 / 40.0 + 1.0 } }
    }

    // ── Bilinear resize [nMels × nFrames] → [melSize × melSize] ──────────────

    private func bilinearResize(_ input: [[Float]], fromRows: Int, fromCols: Int) -> [Float] {
        // Flatten row-major: rows = mel bins, cols = time frames
        var flat = [Float](repeating: 0, count: fromRows * fromCols)
        for r in 0..<fromRows {
            for c in 0..<fromCols {
                flat[r * fromCols + c] = input[r][c]
            }
        }

        var output = [Float](repeating: 0, count: melSize * melSize)

        flat.withUnsafeMutableBufferPointer { srcPtr in
            output.withUnsafeMutableBufferPointer { dstPtr in
                var src = vImage_Buffer(
                    data: srcPtr.baseAddress,
                    height: vImagePixelCount(fromRows),
                    width:  vImagePixelCount(fromCols),
                    rowBytes: fromCols * MemoryLayout<Float>.size)
                var dst = vImage_Buffer(
                    data: dstPtr.baseAddress,
                    height: vImagePixelCount(melSize),
                    width:  vImagePixelCount(melSize),
                    rowBytes: melSize * MemoryLayout<Float>.size)
                // High-quality bilinear resampling (matches scipy.ndimage.zoom order=1)
                vImageScale_PlanarF(&src, &dst, nil, vImage_Flags(kvImageHighQualityResampling))
            }
        }
        return output   // [melSize × melSize] row-major, rows=mel, cols=time
    }

    // ── Mel filterbank construction (Slaney scale, no area normalization) ─────

    private static func buildFilterbank(sampleRate: Int, nFFT: Int, nMels: Int,
                                        fMin: Float, fMax: Float,
                                        nFFTBins: Int) -> [Float] {
        let sr = Float(sampleRate)

        // Slaney mel-scale constants
        let fSp: Float        = 200.0 / 3.0
        let minLogHz: Float   = 1000.0
        let minLogMel: Float  = minLogHz / fSp          // 15.0
        let logStep: Float    = log(6.4) / 27.0         // ≈ 0.06875

        func hzToMel(_ hz: Float) -> Float {
            hz < minLogHz
                ? hz / fSp
                : minLogMel + log(hz / minLogHz) / logStep
        }
        func melToHz(_ mel: Float) -> Float {
            mel < minLogMel
                ? mel * fSp
                : minLogHz * exp(logStep * (mel - minLogMel))
        }

        let melMin = hzToMel(fMin)
        let melMax = hzToMel(fMax)

        // nMels + 2 equally spaced mel points (center + lower + upper for each filter)
        let nPoints = nMels + 2
        let melPoints = (0..<nPoints).map { i -> Float in
            melMin + Float(i) * (melMax - melMin) / Float(nPoints - 1)
        }
        let hzPoints = melPoints.map { melToHz($0) }

        // Convert to FFT bin indices: floor((nFFT + 1) * hz / sr)  ← librosa formula
        let binPoints = hzPoints.map { hz in
            Int(floor(Float(nFFT + 1) * hz / sr))
        }

        // Build filterbank [nMels × nFFTBins] row-major, triangular filters
        var fb = [Float](repeating: 0, count: nMels * nFFTBins)
        for m in 0..<nMels {
            let lower  = binPoints[m]
            let center = binPoints[m + 1]
            let upper  = binPoints[m + 2]

            // Rising slope
            if center > lower {
                for k in lower..<center where k >= 0 && k < nFFTBins {
                    fb[m * nFFTBins + k] = Float(k - lower) / Float(center - lower)
                }
            }
            // Falling slope
            if upper > center {
                for k in center..<upper where k >= 0 && k < nFFTBins {
                    fb[m * nFFTBins + k] = Float(upper - k) / Float(upper - center)
                }
            }
        }
        return fb
    }
}
