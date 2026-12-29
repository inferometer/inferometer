package data

import "strings"

// NormRepoURL lowercases host+path of a repository URL and strips the scheme, "www.", ".git" and trailing slashes, so
// two spellings of one repository compare equal.
func NormRepoURL(u string) string {
	u = strings.ToLower(strings.TrimSpace(u))
	if i := strings.Index(u, "://"); i >= 0 {
		u = u[i+3:]
	}
	u = strings.TrimPrefix(u, "www.")
	u = strings.TrimRight(u, "/")
	u = strings.TrimSuffix(u, ".git")
	return strings.TrimRight(u, "/")
}

// EngineOf returns the engine a run belongs to. Some forks answer with the name of the engine they come from (Basalt-Ampere says
// "basalt"). When the run's source is the repository of a fork in the catalog, the run belongs to that fork. Any other name comes
// back unchanged: someone's own copy of an engine stays with that engine.
func (c *Catalog) EngineOf(name, sourceURL string) string {
	repo := NormRepoURL(sourceURL)
	if repo == "" {
		return name
	}
	for _, e := range c.Engines {
		if e.Relation != "fork" || NormRepoURL(e.RepoURL) != repo {
			continue
		}
		if core, ok := c.Engine(e.CoreEngine); ok && (strings.EqualFold(name, core.ID) || strings.EqualFold(name, core.Engine) || strings.EqualFold(name, core.Name)) {
			return e.Engine
		}
	}
	return name
}
