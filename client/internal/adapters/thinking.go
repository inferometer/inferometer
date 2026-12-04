package adapters

import (
	"strings"

	"github.com/inferometer/inferometer/schema"
)

// ThinkingEffortForModel picks the template's disable-thinking spelling from the model identity. Qwen4
// rejects unknown levels (its template accepts high/low/off), while Inkling's template reads reasoning_effort
// and accepts none. Other models get only enable_thinking=false.
func ThinkingEffortForModel(m schema.ModelInfo) string {
	parts := make([]string, 0, 6)
	if m.UserConfirmed != nil {
		parts = append(parts, m.UserConfirmed.BaseModel, m.UserConfirmed.Quant)
	}
	parts = append(parts, m.Evidence.FileName)
	parts = append(parts, m.Evidence.ServedIDs...)
	if m.Evidence.GGUF != nil {
		parts = append(parts, m.Evidence.GGUF.Name, m.Evidence.GGUF.Basename, m.Evidence.GGUF.Architecture)
	}
	s := strings.ToLower(strings.Join(parts, " "))
	switch {
	case strings.Contains(s, "qwen4"):
		return "off"
	case strings.Contains(s, "inkling"):
		return "none"
	}
	return ""
}
