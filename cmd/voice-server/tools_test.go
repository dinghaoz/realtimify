package main

import (
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"sync"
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
	webSearch(searchBackend{Client: bing.Client(), BingURL: bing.URL}).ServeHTTP(rec, req)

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
	webSearch(searchBackend{Client: bing.Client(), BingURL: bing.URL}).ServeHTTP(rec,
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
	webSearch(searchBackend{Client: bing.Client(), BingURL: bing.URL}).ServeHTTP(rec,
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
	webSearch(searchBackend{Client: bing.Client(), BingURL: bing.URL}).ServeHTTP(rec,
		httptest.NewRequest(http.MethodGet, "/tools/web_search?q=%E6%9D%AD%E5%B7%9E", nil))

	require.Equal(t, http.StatusOK, rec.Code)
	require.Equal(t, 2, calls)
	require.Contains(t, rec.Body.String(), `"title":"杭州"`)
}

func TestWebSearchRequiresAQuery(t *testing.T) {
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/tools/web_search", nil)
	fetch := webSearch(searchBackend{Client: http.DefaultClient, BingURL: "http://unused"})
	fetch.ServeHTTP(rec, req)
	require.Equal(t, http.StatusBadRequest, rec.Code)
	require.Contains(t, rec.Body.String(), "q is required")
}

// braveStub answers a Brave call and records the request it saw.
func braveStub(t *testing.T, status int, body string) (*httptest.Server, func() *http.Request) {
	t.Helper()
	var (
		mu  sync.Mutex
		got *http.Request
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		got = r.Clone(r.Context())
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(srv.Close)
	return srv, func() *http.Request {
		mu.Lock()
		defer mu.Unlock()
		return got
	}
}

// TestWebSearchPrefersBrave: Brave's Chinese results are the reason for the
// key; when it answers, Bing must not even be called.
func TestWebSearchPrefersBrave(t *testing.T) {
	brave, lastRequest := braveStub(t, http.StatusOK, `{"web":{"results":[
		{"title":"杭州天气预报_中国天气网","url":"https://www.weather.com.cn/weather/101210101.shtml",
		 "description":"杭州今天<strong>多云</strong>，15~24℃。"},
		{"title":"杭州 - 维基百科","url":"https://zh.wikipedia.org/wiki/杭州市","description":"浙江省省会"}]}}`)
	bing := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Error("Bing must not be asked while Brave answers")
	}))
	t.Cleanup(bing.Close)

	rec := httptest.NewRecorder()
	webSearch(searchBackend{
		Client: brave.Client(), BraveKey: "secret", BraveURL: brave.URL, BingURL: bing.URL,
	}).ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/tools/web_search?q=%E6%9D%AD%E5%B7%9E%E5%A4%A9%E6%B0%94", nil))

	require.Equal(t, http.StatusOK, rec.Code)
	var out struct {
		Results []searchResult `json:"results"`
	}
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &out))
	require.Len(t, out.Results, 2)
	require.Equal(t, "杭州天气预报_中国天气网", out.Results[0].Title)
	require.Equal(t, "杭州今天多云，15~24℃。", out.Results[0].Snippet,
		"<strong> markup is stripped before the model sees it")

	seen := lastRequest()
	require.NotNil(t, seen)
	require.Equal(t, "secret", seen.Header.Get("X-Subscription-Token"))
	require.Equal(t, "杭州天气", seen.URL.Query().Get("q"))
	require.Equal(t, "cn", seen.URL.Query().Get("country"))
	require.Equal(t, "zh-hans", seen.URL.Query().Get("search_lang"))
}

// TestWebSearchFallsBackToBingWhenBraveIsThrottled: the free tier allows one
// query per second; a burst must still answer instead of telling the caller it
// cannot look anything up.
func TestWebSearchFallsBackToBingWhenBraveIsThrottled(t *testing.T) {
	brave, _ := braveStub(t, http.StatusTooManyRequests, `{"error":"rate limited"}`)
	bing := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/xml")
		_, _ = w.Write([]byte(`<rss version="2.0"><channel><item><title>杭州</title><link>https://example.com</link><description>ok</description></item></channel></rss>`))
	}))
	t.Cleanup(bing.Close)

	rec := httptest.NewRecorder()
	webSearch(searchBackend{
		Client: brave.Client(), BraveKey: "secret", BraveURL: brave.URL, BingURL: bing.URL,
	}).ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/tools/web_search?q=%E6%9D%AD%E5%B7%9E", nil))

	require.Equal(t, http.StatusOK, rec.Code)
	require.Contains(t, rec.Body.String(), `"title":"杭州"`)
}

// TestWebSearchReportsBothBackendsWhenBothFail: the page shows this error, so
// it has to say which backend failed and why.
func TestWebSearchReportsBothBackendsWhenBothFail(t *testing.T) {
	brave, _ := braveStub(t, http.StatusUnauthorized, `{"error":"bad key"}`)
	bing := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "bad gateway", http.StatusBadGateway)
	}))
	t.Cleanup(bing.Close)

	rec := httptest.NewRecorder()
	webSearch(searchBackend{
		Client: brave.Client(), BraveKey: "secret", BraveURL: brave.URL, BingURL: bing.URL,
	}).ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/tools/web_search?q=x", nil))

	require.Equal(t, http.StatusBadGateway, rec.Code)
	require.Contains(t, rec.Body.String(), "brave")
	require.Contains(t, rec.Body.String(), "bing")
	require.Contains(t, rec.Body.String(), "401")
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
