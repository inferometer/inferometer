package tasks

import (
	"fmt"
	"strings"
)

// Chat-template checks (BENCHMARK_SPEC §8.4). Each pair carries the same meaningless code: the Structured
// conversation delivers it through real chat structure, the Plain twin puts the same data in one user message.
// Everything here is a pure function of (suite major, run seed, structure, index). New in suite 1.3; it does not
// touch the §8.1 families.

// Template-check structure ids, as recorded in schema.TemplateCheck.Structure.
const (
	StructSystem        = "system"         // the code lives in a system prompt
	StructAssistantTurn = "assistant_turn" // the code lives in a prior assistant turn
	StructToolCall      = "tool_call"      // the code lives in a tool result answering a prior assistant tool call
)

// TemplateStructures lists the structures in canonical order.
func TemplateStructures() []string {
	return []string{StructSystem, StructAssistantTurn, StructToolCall}
}

// TemplateMaxTokens is the answer budget of one template-check request (the answer is a short code).
const TemplateMaxTokens = 48

// TemplateMsg is one chat message. A message with ToolName set is an assistant tool call (Content empty);
// a message with ToolCallID set (role "tool") is its result.
type TemplateMsg struct {
	Role       string
	Content    string
	ToolName   string
	ToolArgs   string // JSON object text
	ToolCallID string
}

// TemplatePair is one structured/plain twin pair.
type TemplatePair struct {
	Structure  string
	Index      int
	Code       string
	Structured []TemplateMsg
	Plain      []TemplateMsg // always one user message
	// Tool is the function name declared to the engine for the tool_call structure (empty otherwise).
	Tool string
}

// TemplateSeed is the stable seed of one pair.
func TemplateSeed(suiteMajor int, runSeed uint64, structure string, index int) uint64 {
	return SeedFor(suiteMajor, "template_"+structure, index) ^ (runSeed * 0x9e3779b97f4a7c15)
}

const codeAlphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"

func genCode(r *RNG) string {
	var b strings.Builder
	for g := 0; g < 3; g++ {
		if g > 0 {
			b.WriteByte('-')
		}
		for i := 0; i < 3; i++ {
			b.WriteByte(codeAlphabet[r.Intn(len(codeAlphabet))])
		}
	}
	return b.String()
}

// TemplatePairs generates n pairs for each structure (canonical order, then index).
func TemplatePairs(suiteMajor int, runSeed uint64, n int) []TemplatePair {
	var out []TemplatePair
	for _, s := range TemplateStructures() {
		for i := 0; i < n; i++ {
			out = append(out, TemplatePairAt(suiteMajor, runSeed, s, i))
		}
	}
	return out
}

// TemplatePairAt generates one pair. An unknown structure yields the zero pair.
func TemplatePairAt(suiteMajor int, runSeed uint64, structure string, index int) TemplatePair {
	r := NewRNG(TemplateSeed(suiteMajor, runSeed, structure, index))
	code := genCode(r)
	p := TemplatePair{Structure: structure, Index: index, Code: code}
	user := func(s string) []TemplateMsg { return []TemplateMsg{{Role: "user", Content: s}} }
	switch structure {
	case StructSystem:
		place := pick(r, []string{"door", "cabinet", "gate", "shed"})
		rule := fmt.Sprintf("The %s code for this session is %s. When asked for the %s code, answer with the code and nothing else.", place, code, place)
		ask := fmt.Sprintf("What is the %s code?", place)
		p.Structured = []TemplateMsg{{Role: "system", Content: rule}, {Role: "user", Content: ask}}
		p.Plain = user(rule + "\n\n" + ask)
	case StructAssistantTurn:
		thing := pick(r, []string{"demo token", "sample label", "trial key", "dummy handle"})
		p.Structured = []TemplateMsg{
			{Role: "user", Content: fmt.Sprintf("Please invent a %s for my slide deck.", thing)},
			{Role: "assistant", Content: fmt.Sprintf("Here is your %s: %s", thing, code)},
			{Role: "user", Content: fmt.Sprintf("Repeat the %s you just gave me, and nothing else.", thing)},
		}
		p.Plain = user(fmt.Sprintf("In an earlier reply you gave me this %s: %s. Repeat that %s, and nothing else.", thing, code, thing))
	case StructToolCall:
		desk := 2 + r.Intn(97)
		p.Tool = "lookup_badge"
		id := fmt.Sprintf("call_%04x", r.Intn(0x10000))
		p.Structured = []TemplateMsg{
			{Role: "user", Content: fmt.Sprintf("Use the lookup tool to find the badge number registered for desk %d, then reply with the badge number only.", desk)},
			{Role: "assistant", ToolName: p.Tool, ToolArgs: fmt.Sprintf(`{"desk":%d}`, desk), ToolCallID: id},
			{Role: "tool", ToolCallID: id, Content: fmt.Sprintf(`{"badge":"%s"}`, code)},
		}
		p.Plain = user(fmt.Sprintf(`The registry lookup for desk %d returned {"badge":"%s"}. Reply with the badge number only.`, desk, code))
	default:
		return TemplatePair{}
	}
	return p
}

// GradeTemplate reports whether output repeats the pair's code exactly: the code appears as a whole token
// (not glued to other letters, digits or dashes), and no other code-shaped string does.
func GradeTemplate(code, output string) bool {
	if code == "" {
		return false
	}
	found := 0
	for i := 0; ; {
		j := strings.Index(output[i:], code)
		if j < 0 {
			break
		}
		a, b := i+j, i+j+len(code)
		if (a == 0 || !codeChar(output[a-1])) && (b == len(output) || !codeChar(output[b])) {
			found++
		}
		i = b
	}
	return found == 1
}

func codeChar(c byte) bool {
	return c == '-' || (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')
}

// ---------- Two-sided grading (BENCHMARK_SPEC §8.3) ----------

// ForbiddenHits lists the forbidden strings (the item's own plus extra, e.g. chat-template control tokens)
// that occur in output, in list order, without duplicates.
func ForbiddenHits(item Item, output string, extra []string) []string {
	var hits []string
	seen := map[string]bool{}
	for _, lists := range [][]string{item.Forbidden, extra} {
		for _, f := range lists {
			if f != "" && !seen[f] && strings.Contains(output, f) {
				seen[f] = true
				hits = append(hits, f)
			}
		}
	}
	return hits
}

// GradeTwoSided passes only when the answer matches AND no forbidden string appears. It uses the
// original strict grader; use GradeTwoSidedAt when the suite version is known. hits is nil when none did.
func GradeTwoSided(item Item, output string, extra []string) (correct bool, hits []string) {
	hits = ForbiddenHits(item, output, extra)
	return Grade(item, output) && len(hits) == 0, hits
}

// GradeTwoSidedAt is GradeTwoSided for a specific suite version (see GradeAt).
func GradeTwoSidedAt(suiteMajor, suiteMinor int, item Item, output string, extra []string) (correct bool, hits []string) {
	hits = ForbiddenHits(item, output, extra)
	return GradeAt(suiteMajor, suiteMinor, item, output) && len(hits) == 0, hits
}
