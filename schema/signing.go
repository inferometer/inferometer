package schema

import "crypto/sha256"

// Upload signing headers (ARCHITECTURE §6 "Upload signing: what it can and cannot prove").
// The signature identifies an install over time; it does not prove an unmodified official build.
const (
	HeaderPubkey    = "X-Inferometer-Pubkey"
	HeaderSignature = "X-Inferometer-Signature"
	HeaderChallenge = "X-Inferometer-Challenge"
)

// SigningMessage is sha256(gzip body) || challenge || client_version || build_hash, with a NUL
// byte between the text fields so the concatenation is unambiguous. body is the exact request
// body bytes (the gzip stream as sent).
func SigningMessage(body []byte, challenge, clientVersion, buildHash string) []byte {
	sum := sha256.Sum256(body)
	m := make([]byte, 0, 32+len(challenge)+len(clientVersion)+len(buildHash)+2)
	m = append(m, sum[:]...)
	m = append(m, challenge...)
	m = append(m, 0)
	m = append(m, clientVersion...)
	m = append(m, 0)
	m = append(m, buildHash...)
	return m
}

// RefpackSigningMessage is what a reference-pack upload signature covers: a domain tag plus the exact
// compressed pack bytes. Unlike SigningMessage it has no challenge: the install key's role here is to
// identify the uploader across uploads, not to prove a live benchmark run.
func RefpackSigningMessage(body []byte) []byte {
	return append([]byte("inferometer-refpack-v1\x00"), body...)
}

// DeleteMessage is what a delete signature covers: "delete:" + submission id.
func DeleteMessage(id string) []byte { return []byte("delete:" + id) }

// ChallengeID is the public id of a challenge: the first 32 hex chars of sha256(challenge).
// The server stores only the full hash, so the id is derivable by both sides but the token is not.
func ChallengeID(challenge string) string {
	sum := sha256.Sum256([]byte(challenge))
	const hexd = "0123456789abcdef"
	out := make([]byte, 32)
	for i := 0; i < 16; i++ {
		out[2*i], out[2*i+1] = hexd[sum[i]>>4], hexd[sum[i]&15]
	}
	return string(out)
}
