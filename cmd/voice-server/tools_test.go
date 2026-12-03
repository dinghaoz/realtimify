package main

import (
	"context"
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"testing"

	"github.com/dinghaoz/realtimify"
	"github.com/stretchr/testify/require"
)

// allowLoopback makes the public-address guard judge httptest servers on
// 127.0.0.1 as public, so the handler path can still be exercised end to end.
func allowLoopback(t *testing.T) {
	t.Helper()
	previous := lookupIPAddr
	lookupIPAddr = func(context.Context, string) ([]net.IPAddr, error) {
		return []net.IPAddr{{IP: net.ParseIP("93.184.216.34")}}, nil
	}
	t.Cleanup(func() { lookupIPAddr = previous })
}

func TestWebSearchParsesBingRSS(t *testing.T) {
	var gotQuery string
	bing := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotQuery = r.URL.Query().Get("q")
		require.Equal(t, "rss", r.URL.Query().Get("format"))
		w.Header().Set("Content-Type", "text/xml")
		_, _ = w.Write([]byte(`<?xml version="1.0" encoding="utf-8"?>
<rss version="2.0"><channel><title>必应：杭州</title>
<item><title>杭州市_百度百科</title><link>https://baike.baidu.com/item/%E6%9D%AD%E5%B7%9E</link>
<description>杭州市，简称“杭”，浙江省省会 &amp; 超大城市。</description></item>
<item><title>杭州天气</title><link>https://example.com/weather</link><description>今天多云</description></item>
</channel></rss>`))
	}))
	t.Cleanup(bing.Close)

	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/tools/web_search?q="+url.QueryEscape("杭州"), nil)
	webSearch(bing.Client(), bing.URL).ServeHTTP(rec, req)

	require.Equal(t, http.StatusOK, rec.Code)
	require.Equal(t, "杭州", gotQuery)

	var out struct {
		Results []searchResult `json:"results"`
	}
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &out))
	require.Len(t, out.Results, 2)
	require.Equal(t, "杭州市_百度百科", out.Results[0].Title)
	require.Equal(t, "https://baike.baidu.com/item/%E6%9D%AD%E5%B7%9E", out.Results[0].URL)
	require.Equal(t, "杭州市，简称“杭”，浙江省省会 & 超大城市。", out.Results[0].Snippet,
		"entities are decoded before the model sees the snippet")
}

// TestWebSearchSurvivesAProxyBlip: the shared proxy sometimes answers 502 and
// routes the same host fine a moment later; one blip must not make the
// assistant say it cannot look anything up.
func TestWebSearchSurvivesAProxyBlip(t *testing.T) {
	var calls int
	bing := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		if calls <= 2 {
			http.Error(w, "bad gateway", http.StatusBadGateway)
			return
		}
		w.Header().Set("Content-Type", "text/xml")
		_, _ = w.Write([]byte(`<rss version="2.0"><channel><item><title>杭州</title><link>https://example.com</link><description>ok</description></item></channel></rss>`))
	}))
	t.Cleanup(bing.Close)

	rec := httptest.NewRecorder()
	webSearch(bing.Client(), bing.URL).ServeHTTP(rec,
		httptest.NewRequest(http.MethodGet, "/tools/web_search?q=%E6%9D%AD%E5%B7%9E", nil))

	require.Equal(t, http.StatusOK, rec.Code)
	require.Equal(t, 3, calls)
	require.Contains(t, rec.Body.String(), `"title":"杭州"`)
}

func TestWebSearchGivesUpAfterThreeFailures(t *testing.T) {
	bing := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "bad gateway", http.StatusBadGateway)
	}))
	t.Cleanup(bing.Close)

	rec := httptest.NewRecorder()
	webSearch(bing.Client(), bing.URL).ServeHTTP(rec,
		httptest.NewRequest(http.MethodGet, "/tools/web_search?q=x", nil))

	require.Equal(t, http.StatusBadGateway, rec.Code)
	require.Contains(t, rec.Body.String(), "502")
}

// TestWebSearchSurvivesAnEmptyResponse: Bing sometimes answers 200 with an
// empty body; that is a failed search, not an empty result list.
func TestWebSearchSurvivesAnEmptyResponse(t *testing.T) {
	var calls int
	bing := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		if calls == 1 {
			w.WriteHeader(http.StatusOK)
			return
		}
		w.Header().Set("Content-Type", "text/xml")
		_, _ = w.Write([]byte(`<rss version="2.0"><channel><item><title>杭州</title><link>https://example.com</link><description>ok</description></item></channel></rss>`))
	}))
	t.Cleanup(bing.Close)

	rec := httptest.NewRecorder()
	webSearch(bing.Client(), bing.URL).ServeHTTP(rec,
		httptest.NewRequest(http.MethodGet, "/tools/web_search?q=%E6%9D%AD%E5%B7%9E", nil))

	require.Equal(t, http.StatusOK, rec.Code)
	require.Equal(t, 2, calls)
	require.Contains(t, rec.Body.String(), `"title":"杭州"`)
}

func TestWebSearchRequiresAQuery(t *testing.T) {
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/tools/web_search", nil)
	fetch := webSearch(http.DefaultClient, "http://unused")
	fetch.ServeHTTP(rec, req)
	require.Equal(t, http.StatusBadRequest, rec.Code)
	require.Contains(t, rec.Body.String(), "q is required")
}

func TestFetchURLReturnsReadableText(t *testing.T) {
	allowLoopback(t)
	page := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		_, _ = w.Write([]byte(`<html><head><title>西湖简介</title>
<style>body{color:red}</style></head>
<body><script>alert(1)</script>
<h1>西湖</h1><p>西湖位于杭州，是著名的淡水湖。</p>
<p>门票&nbsp;免费</p></body></html>`))
	}))
	t.Cleanup(page.Close)

	rec := httptest.NewRecorder()
	fetch := fetchURL(page.Client())
	fetch.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/tools/fetch_url?url="+url.QueryEscape(page.URL), nil))

	require.Equal(t, http.StatusOK, rec.Code)
	var out struct {
		URL   string `json:"url"`
		Title string `json:"title"`
		Text  string `json:"text"`
	}
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &out))
	require.Equal(t, "西湖简介", out.Title)
	require.Contains(t, out.Text, "西湖位于杭州")
	require.Contains(t, out.Text, "门票 免费")
	require.NotContains(t, out.Text, "alert(1)", "scripts are not page text")
	require.NotContains(t, out.Text, "color:red", "styles are not page text")
}

func TestFetchURLRefusesPrivateAddresses(t *testing.T) {
	fetch := fetchURL(http.DefaultClient)
	for _, target := range []string{
		"http://127.0.0.1/",
		"http://localhost/",
		"http://10.0.0.5/",
		"http://[::1]/",
		"file:///etc/passwd",
	} {
		rec := httptest.NewRecorder()
		fetch.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/tools/fetch_url?url="+url.QueryEscape(target), nil))
		require.Equal(t, http.StatusBadRequest, rec.Code, target)
	}
}

// TestToolClientRefusesARedirectToAPrivateAddress: a public URL that redirects
// inward is the case a one-time check before the first request misses.
func TestToolClientRefusesARedirectToAPrivateAddress(t *testing.T) {
	client := newToolClient()
	req, err := http.NewRequest(http.MethodGet, "http://127.0.0.1/admin", nil)
	require.NoError(t, err)
	require.Error(t, client.CheckRedirect(req, []*http.Request{{URL: req.URL}}),
		"a redirect to a private address must be refused before the second request")
}

// TestToolEndpointsRequireTheAccessKey: the page passes ?key=; an unauthenticated
// caller must not be able to use the server as an open fetch proxy.
func TestToolEndpointsRequireTheAccessKey(t *testing.T) {
	srv := &realtimify.Server{APIKey: "secret"}
	h := authorized(srv, func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("ok"))
	})

	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/tools/web_search?q=x", nil))
	require.Equal(t, http.StatusUnauthorized, rec.Code)

	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/tools/web_search?q=x&key=secret", nil))
	require.Equal(t, http.StatusOK, rec.Code)
}
