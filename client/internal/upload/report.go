package upload

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"
)

// Report is the part of GET /v1/submissions/{id}/report the client prints. Unknown fields are ignored so a newer server
// never breaks an older client.
type Report struct {
	ID    string `json:"id"`
	Speed struct {
		Verdict string `json:"verdict"`
		Metrics []struct {
			ID         string   `json:"id"`
			Value      float64  `json:"value"`
			Percentile *float64 `json:"percentile"`
			GroupLabel string   `json:"group_label"`
			Verdict    string   `json:"verdict"`
			Peers      *struct {
				N int `json:"n"`
			} `json:"peers"`
		} `json:"metrics"`
	} `json:"speed"`
	Accuracy struct {
		Verdict string `json:"verdict"`
	} `json:"accuracy"`
	Recommendations []struct {
		Kind string `json:"kind"`
		Text string `json:"text"`
	} `json:"recommendations"`
}

// FetchReport gets the post-upload report once (no retries: the summary is a courtesy, never a reason to wait).
func (c *Client) FetchReport(ctx context.Context, id string) (*Report, error) {
	base, err := c.base()
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, base+"/v1/submissions/"+url.PathEscape(id)+"/report", nil)
	if err != nil {
		return nil, err
	}
	httpc := c.httpc()
	if httpc.Timeout == 0 || httpc.Timeout > 20*time.Second {
		cp := *httpc
		cp.Timeout = 20 * time.Second
		httpc = &cp
	}
	resp, err := httpc.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		return nil, readAPIError(resp)
	}
	defer resp.Body.Close()
	var rep Report
	if err := json.NewDecoder(io.LimitReader(resp.Body, 4<<20)).Decode(&rep); err != nil {
		return nil, fmt.Errorf("report: %w", err)
	}
	return &rep, nil
}

// ReportLink is the site page of a submission's report: the upload URL (<site>/s/<id>) with /r/ instead of /s/.
func ReportLink(uploadURL, server, id string) string {
	if p, ok := strings.CutSuffix(uploadURL, "/s/"+id); ok {
		return p + "/r/" + id
	}
	return strings.TrimRight(server, "/") + "/r/" + id
}

func lowerFirst(s string) string {
	if s == "" {
		return s
	}
	return strings.ToLower(s[:1]) + s[1:]
}

// Summary returns the short terminal summary: Speed, Accuracy and (when there is evidence) one Tip.
func (r *Report) Summary() []string {
	var lines []string
	speed := "not enough similar runs yet to compare (a group needs 3 other machines)"
	prefix := ""
	for _, m := range r.Speed.Metrics {
		if m.ID == "tg_d0_c1" {
			prefix = fmt.Sprintf("tg %.3g tok/s, ", m.Value)
			if m.Verdict != "" {
				speed = lowerFirst(m.Verdict)
			}
		}
	}
	lines = append(lines, "Speed:    "+prefix+speed)
	if v := strings.TrimSpace(r.Accuracy.Verdict); v != "" {
		lines = append(lines, "Accuracy: "+lowerFirst(v))
	}
	if len(r.Recommendations) > 0 {
		lines = append(lines, "Tip:      "+strings.TrimSpace(r.Recommendations[0].Text))
	}
	return lines
}
