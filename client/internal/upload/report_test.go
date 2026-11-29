package upload

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

const sampleReport = `{"id":"abc","future_field":1,"speed":{"verdict":"Faster than 73% of RTX 2070 SUPER runs (n=12)","metrics":[
 {"id":"pp512","value":981,"percentile":40,"verdict":"Slower"},
 {"id":"tg_d0_c1","value":77.45,"percentile":73,"verdict":"Faster than 73% of RTX 2070 SUPER runs (n=12)","peers":{"n":12}}]},
 "accuracy":{"verdict":"Level C (crowd-relative), KL divergence normal for this file, canaries 4/4 valid"},
 "recommendations":[{"kind":"engine","text":"On RTX 2070 SUPER, llama.cpp/CUDA runs a median 1.18× faster (95% CI 1.09–1.27, n=9 machines)."}]}`

func TestFetchReportAndSummary(t *testing.T) {
	hits := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits++
		if r.URL.Path != "/v1/submissions/abc/report" {
			t.Errorf("path %s", r.URL.Path)
		}
		w.Write([]byte(sampleReport))
	}))
	defer srv.Close()
	rep, err := (&Client{Server: srv.URL}).FetchReport(context.Background(), "abc")
	if err != nil {
		t.Fatal(err)
	}
	got := strings.Join(rep.Summary(), "\n")
	for _, want := range []string{"Speed:    tg 77.5 tok/s, faster than 73% of RTX 2070 SUPER runs (n=12)", "Accuracy: level C (crowd-relative)", "Tip:      On RTX 2070 SUPER, llama.cpp/CUDA runs a median 1.18×"} {
		if !strings.Contains(got, want) {
			t.Errorf("summary missing %q in:\n%s", want, got)
		}
	}
	if hits != 1 {
		t.Errorf("hits = %d", hits)
	}
}

func TestFetchReportFailsSoftly(t *testing.T) {
	for _, code := range []int{404, 429, 500, 501} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { http.Error(w, `{"error":"nope"}`, code) }))
		hits := 0
		srv.Config.Handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { hits++; w.WriteHeader(code) })
		_, err := (&Client{Server: srv.URL}).FetchReport(context.Background(), "abc")
		srv.Close()
		if err == nil || hits != 1 {
			t.Errorf("code %d: err=%v hits=%d (want one error and no retries)", code, err, hits)
		}
	}
	if _, err := (&Client{}).FetchReport(context.Background(), "x"); err != ErrDisabled {
		t.Errorf("no server: %v", err)
	}
}

func TestSummaryWithoutPeers(t *testing.T) {
	var r Report
	lines := r.Summary()
	if len(lines) != 1 || !strings.Contains(lines[0], "not enough similar runs") {
		t.Errorf("lines = %v", lines)
	}
}

func TestReportLink(t *testing.T) {
	for _, c := range []struct{ up, server, id, want string }{
		{"https://site.test/s/abc", "https://api.test", "abc", "https://site.test/r/abc"},
		{"", "https://api.test/", "abc", "https://api.test/r/abc"},
	} {
		if got := ReportLink(c.up, c.server, c.id); got != c.want {
			t.Errorf("got %s want %s", got, c.want)
		}
	}
}
