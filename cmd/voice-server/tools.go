package main

// Tool endpoints for the browser demo. In the Live protocol the client runs
// the functions the model asks for; these two need the open web, which the
// page cannot reach directly (CORS) and should not hold keys for, so it calls
// these same-origin endpoints and reports the result back in a toolResponse.

import (
	"context"
	"encoding/json"
	"encoding/xml"
	"errors"
	"fmt"
	"html"
	"io"
	"net"
	"net/http"
	"net/url"
	"regexp"
	"strings"
	"time"

	"github.com/dinghaoz/realtimify"
)

const (
	toolUserAgent = "realtimify-voice-demo/1.0"
	maxFetchBytes = 4 << 20
	maxTextRunes  = 4000
)

// authorized wraps a tool endpoint with the same access key as the rest of the
// demo; the page passes it as ?key= like it does for /providers.
func authorized(srv *realtimify.Server, next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if !srv.Authorized(r) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = w.Write([]byte(`{"error":"unauthorized"}`))
			return
		}
		next(w, r)
	}
}

type rssFeed struct {
	Items []struct {
		Title       string `xml:"title"`
		Link        string `xml:"link"`
		Description string `xml:"description"`
	} `xml:"channel>item"`
}

type searchResult struct {
	Title   string `json:"title"`
	URL     string `json:"url"`
	Snippet string `json:"snippet"`
}

// webSearch asks Bing's RSS feed for a query. A search API with its own key
// would be sturdier, but this deployment has none and the RSS endpoint is the
// one the studio's network can actually reach.
func webSearch(client *http.Client, bingURL string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		q := strings.TrimSpace(r.URL.Query().Get("q"))
		if q == "" {
			writeError(w, http.StatusBadRequest, "q is required")
			return
		}
		q = clipRunes(q, 200)

		target := bingURL + "?q=" + url.QueryEscape(q) + "&format=rss"
		feed, err := fetchSearchFeed(r.Context(), client, target)
		if err != nil {
			writeError(w, http.StatusBadGateway, "search failed: "+err.Error())
			return
		}

		results := make([]searchResult, 0, 5)
		for _, item := range feed.Items {
			if len(results) == 5 {
				break
			}
			results = append(results, searchResult{
				Title:   strings.TrimSpace(html.UnescapeString(item.Title)),
				URL:     strings.TrimSpace(item.Link),
				Snippet: clipRunes(htmlToText(item.Description), 400),
			})
		}
		writeJSON(w, map[string]any{"results": results})
	}
}

// fetchSearchFeed retries the whole request, decode included. The shared proxy
// and Bing itself both answer 5xx — or a 200 with an empty body — under load,
// and one bad answer used to make the assistant tell the caller it could not
// look anything up.
func fetchSearchFeed(ctx context.Context, client *http.Client, target string) (rssFeed, error) {
	var lastErr error
	for attempt := 0; attempt < 3; attempt++ {
		if attempt > 0 {
			select {
			case <-ctx.Done():
				return rssFeed{}, ctx.Err()
			case <-time.After(time.Duration(attempt) * 400 * time.Millisecond):
			}
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, target, nil)
		if err != nil {
			return rssFeed{}, err
		}
		req.Header.Set("User-Agent", toolUserAgent)
		req.Header.Set("Accept-Language", "zh-CN,zh;q=0.9,en;q=0.8")
		resp, err := client.Do(req)
		if err != nil {
			lastErr = err
			continue
		}
		if resp.StatusCode != http.StatusOK {
			lastErr = fmt.Errorf("upstream returned %s", resp.Status)
			_ = resp.Body.Close()
			continue
		}
		var feed rssFeed
		err = xml.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&feed)
		_ = resp.Body.Close()
		if err != nil {
			lastErr = fmt.Errorf("unreadable search response: %w", err)
			continue
		}
		return feed, nil
	}
	return rssFeed{}, lastErr
}

// fetchURL returns the readable text of one public web page. The voice model
// only needs prose, so scripts, styles and markup are stripped.
func fetchURL(client *http.Client) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		raw := strings.TrimSpace(r.URL.Query().Get("url"))
		if raw == "" {
			writeError(w, http.StatusBadRequest, "url is required")
			return
		}
		target, err := url.Parse(raw)
		if err != nil {
			writeError(w, http.StatusBadRequest, "invalid url")
			return
		}
		if err := assertPublicURL(target); err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}

		req, err := http.NewRequestWithContext(r.Context(), http.MethodGet, target.String(), nil)
		if err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		req.Header.Set("User-Agent", toolUserAgent)
		req.Header.Set("Accept", "text/html,text/plain;q=0.9,*/*;q=0.1")
		resp, err := doWithRetry(client, req)
		if err != nil {
			writeError(w, http.StatusBadGateway, "fetch failed: "+err.Error())
			return
		}
		defer func() { _ = resp.Body.Close() }()
		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			writeError(w, http.StatusBadGateway, "fetch returned "+resp.Status)
			return
		}

		ctype := resp.Header.Get("Content-Type")
		body, err := io.ReadAll(io.LimitReader(resp.Body, maxFetchBytes))
		if err != nil {
			writeError(w, http.StatusBadGateway, "read failed: "+err.Error())
			return
		}
		var text string
		switch {
		case strings.Contains(ctype, "text/html"), strings.Contains(ctype, "application/xhtml"):
			text = htmlToText(string(body))
		case strings.HasPrefix(ctype, "text/plain"), ctype == "":
			text = string(body)
		default:
			writeError(w, http.StatusUnsupportedMediaType, "not a readable page ("+ctype+")")
			return
		}

		writeJSON(w, map[string]any{
			"url":   resp.Request.URL.String(),
			"title": clipRunes(pageTitle(string(body)), 200),
			"text":  clipRunes(text, maxTextRunes),
		})
	}
}

// doWithRetry retries a GET up to three times. The demo box reaches the web
// through a shared proxy that sometimes answers 502 for a host it routes fine
// a moment later; without this, one blip makes the assistant tell the caller it
// could not look anything up.
func doWithRetry(client *http.Client, req *http.Request) (*http.Response, error) {
	var lastErr error
	for attempt := 0; attempt < 3; attempt++ {
		if attempt > 0 {
			select {
			case <-req.Context().Done():
				return nil, req.Context().Err()
			case <-time.After(250 * time.Millisecond):
			}
		}
		resp, err := client.Do(req)
		if err != nil {
			lastErr = err
			continue
		}
		if resp.StatusCode >= http.StatusInternalServerError {
			lastErr = fmt.Errorf("upstream returned %s", resp.Status)
			_ = resp.Body.Close()
			continue
		}
		return resp, nil
	}
	return nil, lastErr
}

// newToolClient builds the HTTP client both tools share. Redirects are also
// checked: a public URL may redirect to a private one.
func newToolClient() *http.Client {
	return &http.Client{
		Timeout: 20 * time.Second,
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			if len(via) >= 5 {
				return errors.New("too many redirects")
			}
			return assertPublicURL(req.URL)
		},
	}
}

// lookupIPAddr is a seam for tests that serve pages from loopback.
var lookupIPAddr = net.DefaultResolver.LookupIPAddr

// assertPublicURL refuses anything but http(s) to a resolvable public host, so
// the demo cannot be talked into reading this machine, the LAN, or cloud
// metadata. DNS is re-resolved per redirect; the check is not pinned to the
// dial, which is acceptable for a password-gated demo.
func assertPublicURL(u *url.URL) error {
	if u.Scheme != "http" && u.Scheme != "https" {
		return errors.New("only http(s) urls can be fetched")
	}
	host := u.Hostname()
	if host == "" {
		return errors.New("url has no host")
	}
	ips, err := lookupIPAddr(context.Background(), host)
	if err != nil {
		return fmt.Errorf("cannot resolve %s", host)
	}
	for _, ip := range ips {
		if !publicIP(ip.IP) {
			return fmt.Errorf("%s resolves to a private address", host)
		}
	}
	return nil
}

func publicIP(ip net.IP) bool {
	return !(ip.IsLoopback() || ip.IsPrivate() || ip.IsUnspecified() ||
		ip.IsLinkLocalUnicast() || ip.IsLinkLocalMulticast() || ip.IsMulticast())
}

var (
	// Go's regexp has no backreferences, so the closing tag is the same
	// alternation as the opening one.
	dropRE  = regexp.MustCompile(`(?is)<(head|script|style|noscript|template|svg)\b[^>]*>.*?</(?:head|script|style|noscript|template|svg)\s*>`)
	tagRE   = regexp.MustCompile(`(?s)<[^>]+>`)
	titleRE = regexp.MustCompile(`(?is)<title[^>]*>(.*?)</title>`)
	spaceRE = regexp.MustCompile(`[\t\r\f\v  ]+`)
	blankRE = regexp.MustCompile(`\n[ \t]*\n+`)
)

// htmlToText flattens a page to its prose: scripts and styles dropped, tags
// removed, entities decoded, whitespace collapsed.
func htmlToText(page string) string {
	page = dropRE.ReplaceAllString(page, " ")
	page = tagRE.ReplaceAllString(page, "\n")
	page = html.UnescapeString(page)
	page = spaceRE.ReplaceAllString(page, " ")
	lines := make([]string, 0, 64)
	for _, line := range strings.Split(page, "\n") {
		line = strings.TrimSpace(line)
		if line != "" {
			lines = append(lines, line)
		}
	}
	return blankRE.ReplaceAllString(strings.Join(lines, "\n"), "\n")
}

func pageTitle(page string) string {
	if m := titleRE.FindStringSubmatch(page); m != nil {
		return strings.TrimSpace(html.UnescapeString(m[1]))
	}
	return ""
}

func clipRunes(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n]) + "…"
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	_ = json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, code int, msg string) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(map[string]string{"error": msg})
}
