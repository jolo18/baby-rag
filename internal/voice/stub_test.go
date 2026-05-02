package voice

import (
	"context"
	"testing"
	"time"
)

func TestStubSTT_RunsScript(t *testing.T) {
	stt := &StubSTT{Script: []ScriptedTranscript{
		{Delay: time.Millisecond, Text: "hello", IsFinal: false},
		{Delay: time.Millisecond, Text: "hello world", IsFinal: true},
	}}
	in := make(chan AudioFrame)
	close(in)
	out, err := stt.Recognize(context.Background(), in)
	if err != nil {
		t.Fatal(err)
	}
	var got []Transcript
	for tr := range out {
		got = append(got, tr)
	}
	if len(got) != 2 || got[1].Text != "hello world" || !got[1].IsFinal {
		t.Fatalf("got %+v", got)
	}
}

func TestStubTTS_EmitsFramePerText(t *testing.T) {
	tts := NewStubTTS()
	in := make(chan string, 3)
	in <- "hello"
	in <- "world"
	close(in)
	out, err := tts.Speak(context.Background(), in)
	if err != nil {
		t.Fatal(err)
	}
	var frames int
	for f := range out {
		if !f.Final {
			frames++
		}
	}
	if frames != 2 {
		t.Fatalf("want 2 frames, got %d", frames)
	}
}

func TestEnergyVAD_DetectsLoudFrame(t *testing.T) {
	v := NewEnergyVAD()
	silent := make([]byte, 320) // all zero
	if v.Detect(silent, 16000) {
		t.Fatal("silent frame should not be speech")
	}
	loud := make([]byte, 320)
	for i := 0; i < len(loud); i += 2 {
		loud[i] = 0x00
		loud[i+1] = 0x10 // ~4096 amplitude
	}
	if !v.Detect(loud, 16000) {
		t.Fatal("loud frame should be speech")
	}
}

func TestMulawRoundtrip(t *testing.T) {
	in := []int16{0, 1024, -1024, 5000, -5000, 16000, -16000}
	enc := MulawEncode(in)
	dec := MulawDecode(enc)
	for i := range in {
		// μ-law is lossy; allow up to ~5% relative error or absolute small delta.
		diff := int(dec[i]) - int(in[i])
		if diff < 0 {
			diff = -diff
		}
		if diff > 1500 {
			t.Errorf("sample %d: in=%d out=%d", i, in[i], dec[i])
		}
	}
}

func TestResample_8kTo16k(t *testing.T) {
	in := []int16{100, 200, 300, 400}
	out := Resample(in, 8000, 16000)
	if len(out) != 8 {
		t.Fatalf("want 8, got %d", len(out))
	}
}

func TestPCMRoundtrip(t *testing.T) {
	in := []int16{0, -1, 1, 32767, -32768}
	got := PCMSamples(PCMBytes(in))
	for i := range in {
		if got[i] != in[i] {
			t.Errorf("idx %d: got %d want %d", i, got[i], in[i])
		}
	}
}
