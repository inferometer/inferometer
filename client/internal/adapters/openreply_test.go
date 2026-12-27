package adapters

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// The prompt ends where the template would put the words of a finished reply.
func TestOpenReply(t *testing.T) {
	type body struct {
		Messages []Message
		Kwargs   map[string]any `json:"chat_template_kwargs"`
	}
	for _, c := range []struct {
		name   string
		render func(b body) (string, bool) // false: the template refuses
		want   string                      // "" = an error
	}{
		{"Inkling, effort first", func(b body) (string, bool) {
			s := "<|effort|>" + b.Kwargs["reasoning_effort"].(string) + "\n"
			for _, m := range b.Messages {
				if m.Role == "assistant" {
					s += "<|message_model|><|content_text|>" + m.Content + "<|end_message|>"
				} else {
					s += "<|message_user|>" + m.Content + "<|end_message|>"
				}
			}
			return s, true
		}, "<|effort|>none\n<|message_user|>2+2?<|end_message|><|message_model|><|content_text|>"},
		{"a template that refuses the effort", func(b body) (string, bool) {
			_, has := b.Kwargs["reasoning_effort"]
			return "[user]" + b.Messages[0].Content + "[model]" + b.Messages[1].Content + "[user]", !has && b.Kwargs["enable_thinking"] == false
		}, "[user]2+2?[model]"},
		{"a template that drops the reply", func(b body) (string, bool) { return b.Messages[0].Content, true }, ""},
	} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var b body
			if err := json.NewDecoder(r.Body).Decode(&b); err != nil || r.URL.Path != "/apply-template" {
				t.Errorf("%s: %v", r.URL.Path, err)
			}
			s, ok := c.render(b)
			if !ok {
				http.Error(w, "unknown effort", http.StatusInternalServerError)
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]string{"prompt": s})
		}))
		f, _ := Get("llama.cpp")
		o := f(srv.URL, "", nil).(ReplyOpener)
		got, err := o.OpenReply(context.Background(), []Message{{Role: "user", Content: "2+2?"}}, "none")
		if !o.CanOpenReply() || got != c.want || (err == nil) != (c.want != "") || strings.Contains(got, replyMark) {
			t.Errorf("%s: %q, %v", c.name, got, err)
		}
		srv.Close()
	}
	f, _ := Get("vllm")
	if o, ok := f("http://x", "", nil).(ReplyOpener); ok && o.CanOpenReply() {
		t.Error("vLLM has no route for its chat template")
	}
}
