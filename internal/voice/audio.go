package voice

import "math"

// MulawDecode decodes a μ-law byte stream into PCM s16le. Twilio's media
// streams arrive at 8kHz μ-law; we resample to 16kHz before feeding STT.
func MulawDecode(in []byte) []int16 {
	out := make([]int16, len(in))
	for i, b := range in {
		out[i] = mulawTable[b]
	}
	return out
}

// MulawEncode encodes PCM s16le into μ-law bytes (one byte per sample).
func MulawEncode(in []int16) []byte {
	out := make([]byte, len(in))
	for i, s := range in {
		out[i] = encodeMulaw(s)
	}
	return out
}

// Resample is a linear-interpolation resampler from src→dst sample rate.
// Acceptable for voice; not audiophile.
func Resample(in []int16, srcRate, dstRate int) []int16 {
	if srcRate == dstRate || len(in) == 0 {
		out := make([]int16, len(in))
		copy(out, in)
		return out
	}
	ratio := float64(dstRate) / float64(srcRate)
	dstN := int(math.Round(float64(len(in)) * ratio))
	out := make([]int16, dstN)
	for i := 0; i < dstN; i++ {
		srcIdx := float64(i) / ratio
		lo := int(srcIdx)
		hi := lo + 1
		if hi >= len(in) {
			out[i] = in[len(in)-1]
			continue
		}
		frac := srcIdx - float64(lo)
		out[i] = int16(float64(in[lo])*(1-frac) + float64(in[hi])*frac)
	}
	return out
}

// PCMBytes packs int16 samples into little-endian bytes.
func PCMBytes(s []int16) []byte {
	b := make([]byte, len(s)*2)
	for i, v := range s {
		b[2*i] = byte(v & 0xff)
		b[2*i+1] = byte((v >> 8) & 0xff)
	}
	return b
}

// PCMSamples decodes little-endian bytes into int16 samples.
func PCMSamples(b []byte) []int16 {
	n := len(b) / 2
	s := make([]int16, n)
	for i := 0; i < n; i++ {
		s[i] = int16(b[2*i]) | int16(b[2*i+1])<<8
	}
	return s
}

// μ-law tables (G.711). Generated lazily to avoid 256-entry static literal.
var mulawTable = func() [256]int16 {
	var t [256]int16
	for i := 0; i < 256; i++ {
		t[i] = decodeMulaw(byte(i))
	}
	return t
}()

func decodeMulaw(u byte) int16 {
	u = ^u
	sign := u & 0x80
	exponent := (u >> 4) & 0x07
	mantissa := u & 0x0f
	sample := int16(((int(mantissa) << 3) + 0x84) << exponent)
	sample -= 0x84
	if sign != 0 {
		sample = -sample
	}
	return sample
}

func encodeMulaw(s int16) byte {
	const bias = 0x84
	const clip = 32635
	sign := byte(0)
	if s < 0 {
		s = -s
		sign = 0x80
	}
	if s > clip {
		s = clip
	}
	s += bias
	exponent := byte(7)
	mask := int16(0x4000)
	for ; exponent > 0; exponent-- {
		if s&mask != 0 {
			break
		}
		mask >>= 1
	}
	mantissa := byte((s >> (int(exponent) + 3)) & 0x0f)
	return ^(sign | (exponent << 4) | mantissa)
}
