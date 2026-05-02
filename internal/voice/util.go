package voice

import (
	"encoding/base64"
	"sync/atomic"
)

var contextIDCounter atomic.Int64

func b64decode(s string) ([]byte, error) {
	return base64.StdEncoding.DecodeString(s)
}
