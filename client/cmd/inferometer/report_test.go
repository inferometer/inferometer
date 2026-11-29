package main

import (
	"bytes"
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/inferometer/inferometer/client/internal/upload"
)

func TestShowReportPrintsSummaryAndLink(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"speed":{"metrics":[{"id":"tg_d0_c1","value":77.45,"verdict":"Faster than 73% of X (n=12)"}]},"accuracy":{"verdict":"Level C (crowd-relative)"},"recommendations":[{"text":"Tip text."}]}`))
	}))
	defer srv.Close()
	var out bytes.Buffer
	c := &upload.Client{Server: srv.URL}
	showReport(context.Background(), &out, c, &upload.Result{ID: "abc", URL: "https://site.test/s/abc"}, srv.URL, false)
	for _, want := range []string{"Speed:    tg 77.5 tok/s, faster than 73% of X (n=12)", "Accuracy: level C", "Tip:      Tip text.", "Report:   https://site.test/r/abc"} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("missing %q in\n%s", want, out.String())
		}
	}
}

func TestShowReportFailsSoft(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { http.Error(w, "boom", 500) }))
	defer srv.Close()
	var out bytes.Buffer
	// open=false: the browser must never start on its own; a 500 must still leave the link
	showReport(context.Background(), &out, &upload.Client{Server: srv.URL}, &upload.Result{ID: "abc", URL: srv.URL + "/s/abc"}, srv.URL, false)
	if !strings.Contains(out.String(), "no summary available") || !strings.Contains(out.String(), "Report:   "+srv.URL+"/r/abc") {
		t.Errorf("output:\n%s", out.String())
	}
}
