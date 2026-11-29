package refpack

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"
)

// HFAPI is the Hugging Face API base (variable for tests).
var HFAPI = "https://huggingface.co"

// HFSizeGB sums the safetensors file sizes of a repo via the public API (no weights are downloaded).
func HFSizeGB(ctx context.Context, hc *http.Client, repo, revision string) (float64, error) {
	if hc == nil {
		hc = &http.Client{Timeout: 30 * time.Second}
	}
	u := strings.TrimRight(HFAPI, "/") + "/api/models/" + repo + "?blobs=true"
	if revision != "" {
		u = strings.TrimRight(HFAPI, "/") + "/api/models/" + repo + "/revision/" + revision + "?blobs=true"
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return 0, err
	}
	resp, err := hc.Do(req)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return 0, fmt.Errorf("HTTP %d", resp.StatusCode)
	}
	var v struct {
		Siblings []struct {
			Name string `json:"rfilename"`
			Size int64  `json:"size"`
		} `json:"siblings"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&v); err != nil {
		return 0, err
	}
	var n int64
	for _, s := range v.Siblings {
		if strings.HasSuffix(s.Name, ".safetensors") {
			n += s.Size
		}
	}
	return float64(n) / (1 << 30), nil
}
