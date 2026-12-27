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
		req := GenRequest{Messages: []Message{{Role: "user", Content: "2+2?"}}}
		err := o.OpenReply(context.Background(), &req, "none", "")
		got := req.Prompt
		if !o.CanOpenReply() || got != c.want || (err == nil) != (c.want != "") || strings.Contains(got, replyMark) {
			t.Errorf("%s: %q, %v", c.name, got, err)
		}
		srv.Close()
	}
	f, _ := Get("polystrata")
	if o, ok := f("http://x", "", nil).(ReplyOpener); ok && o.CanOpenReply() {
		t.Error("PolyStrata can neither show its template nor continue a reply")
	}
}

// The empty block comes from what the template puts at the start of a new reply.
func TestThinkingBlock(t *testing.T) {
	for _, c := range []struct{ start, want string }{
		{"<think>\n", "<think>\n\n</think>\n\n"},
		{"<think>\n\n</think>\n\n", "<think>\n\n</think>\n\n"},
		{"<think></think>", "<think></think>"},
		{"<seed:think>", "<seed:think>\n\n</seed:think>\n\n"},
		{"[THINK]", "[THINK][/THINK]"},
		{"", ""},
		{"<|channel|>", ""},
	} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var b struct{ Messages []Message }
			_ = json.NewDecoder(r.Body).Decode(&b)
			s := ""
			for _, m := range b.Messages {
				s += "[" + m.Role + "]" + m.Content
			}
			if b.Messages[len(b.Messages)-1].Role == "user" {
				s += "[assistant]" + c.start
			}
			_ = json.NewEncoder(w).Encode(map[string]string{"prompt": s})
		}))
		f, _ := Get("llama.cpp")
		o := f(srv.URL, "", nil).(ReplyOpener)
		msgs := []Message{{Role: "user", Content: "2+2?"}}
		if got := o.ThinkingBlock(context.Background(), msgs, "none"); got != c.want {
			t.Errorf("%q: %q, want %q", c.start, got, c.want)
		}
		req := GenRequest{Messages: msgs}
		if err := o.OpenReply(context.Background(), &req, "none", c.want); err != nil || !req.Raw || req.Prompt != "[user]2+2?[assistant]"+c.want {
			t.Errorf("%v, %+v", err, req)
		}
		srv.Close()
	}
	if got := EmptyThinking("The answer is 4, not <think>"); got != "" {
		t.Errorf("a tag inside the text: %q", got)
	}
}

// vLLM goes on writing a trailing assistant message. SGLang writes the prompt of a new reply and adds the message to it (serving_chat.py,
// _handle_last_assistant_message): an empty message opens nothing there.
func TestContinueReply(t *testing.T) {
	f, _ := Get("sglang")
	if o, ok := f("http://x", "m", nil).(ReplyOpener); ok && o.CanOpenReply() {
		t.Error("SGLang cannot open a reply")
	}
	for _, name := range []string{"vllm"} {
		for _, block := range []string{"", "<think>\n\n</think>\n\n"} {
			var b struct {
				Messages []Message
				Continue bool  `json:"continue_final_message"`
				Add      *bool `json:"add_generation_prompt"`
			}
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/v1/chat/completions" {
					_ = json.NewDecoder(r.Body).Decode(&b)
				}
				http.Error(w, "no", http.StatusBadRequest)
			}))
			f, _ := Get(name)
			a := f(srv.URL, "m", srv.Client())
			req := GenRequest{Messages: []Message{{Role: "user", Content: "2+2?"}}, MaxTokens: 5, DisableThinking: true}
			if err := a.(ReplyOpener).OpenReply(context.Background(), &req, "none", block); err != nil {
				t.Fatal(err)
			}
			_, _ = a.Complete(context.Background(), req)
			srv.Close()
			if len(b.Messages) != 2 || b.Messages[1].Role != "assistant" || b.Messages[1].Content != block || !b.Continue || b.Add == nil || *b.Add {
				t.Errorf("%s: %+v", name, b)
			}
		}
	}
}
