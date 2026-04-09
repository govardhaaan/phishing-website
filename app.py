from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd
from urllib.parse import urlparse
import plotly.graph_objects as go
import plotly.io as pio
import re
import datetime
import os
import tldextract


app = Flask(__name__)
app.secret_key = 'phishing_detection_fyp_secret'

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Load ensemble model ───────────────────────────────────────────────────────
ensemble_model = joblib.load(os.path.join(BASE_DIR, 'notebook', 'ensemble_model.pkl'))

SUSPICIOUS_KEYWORDS = [
    'login', 'signin', 'verify', 'account', 'secure', 'update',
    'bank', 'paypal', 'confirm', 'password', 'credential', 'ebay',
    'amazon', 'apple', 'microsoft', 'google', 'netflix', 'free', 'winner'
]
IP_PATTERN = re.compile(r'(\d{1,3}\.){3}\d{1,3}')

FEATURE_COLS = [
    'url_length', 'domain_length', 'path_length', 'https', 'num_subdomains',
    'has_ip', 'num_dots', 'num_hyphens', 'num_special', 'has_at',
    'has_suspicious', 'query_len', 'double_slash'
]

scan_history = []


def count_special_chars(url):
    return sum(1 for c in url if c in '@?-=.#%+~,$&!')


def extract_features(url):
    parsed   = urlparse(url)
    ext      = tldextract.extract(url)
    hostname = parsed.hostname or ''

    url_length     = len(url)
    domain_length  = len(parsed.netloc)
    path_length    = len(parsed.path)
    https          = 1 if parsed.scheme == 'https' else 0
    num_subdomains = len(hostname.split('.')) - 2 if hostname else 0
    has_ip         = 1 if IP_PATTERN.search(hostname) else 0
    num_dots       = url.count('.')
    num_hyphens    = url.count('-')
    num_special    = count_special_chars(url)
    has_at         = 1 if '@' in url else 0
    has_suspicious = 1 if any(k in url.lower() for k in SUSPICIOUS_KEYWORDS) else 0
    query_len      = len(parsed.query)
    double_slash   = 1 if '//' in parsed.path else 0
    tld            = ext.suffix or 'unknown'

    features = pd.DataFrame([[
        url_length, domain_length, path_length, https, num_subdomains,
        has_ip, num_dots, num_hyphens, num_special, has_at,
        has_suspicious, query_len, double_slash
    ]], columns=FEATURE_COLS)

    detail = {
        'url_length': url_length, 'domain_length': domain_length,
        'path_length': path_length, 'https': https, 'num_subdomains': num_subdomains,
        'has_ip_address': has_ip, 'num_dots': num_dots, 'num_hyphens': num_hyphens,
        'num_special_chars': num_special, 'has_at_symbol': has_at,
        'has_suspicious_keyword': has_suspicious, 'query_string_length': query_len,
        'double_slash_in_path': double_slash, 'tld': tld,
    }
    return features, detail


def risk_score(detail, pred):
    score = 0
    score += min(detail['url_length'] / 5, 20)
    score += min(detail['num_special_chars'] * 1.5, 15)
    score += 25 if detail['has_ip_address'] else 0
    score += 15 if detail['has_at_symbol'] else 0
    score += 10 if detail['has_suspicious_keyword'] else 0
    score += 10 if not detail['https'] else 0
    score += 5  if detail['double_slash_in_path'] else 0
    score += 5  if detail['num_hyphens'] > 3 else 0
    if pred == 1:
        score += 20
    return min(int(score), 100)


def risk_level(score):
    if score >= 70:   return 'High',   '#e53935'
    elif score >= 40: return 'Medium', '#fb8c00'
    else:             return 'Low',    '#43a047'


def make_pie_chart(history):
    phishing_count   = sum(1 for h in history if h['result'] == 'Phishing')
    legitimate_count = len(history) - phishing_count
    if not history:
        phishing_count, legitimate_count = 1, 1
    fig = go.Figure(data=[go.Pie(
        labels=['Phishing', 'Legitimate'], values=[phishing_count, legitimate_count],
        hole=0.4, marker_colors=['#e53935', '#43a047']
    )])
    fig.update_layout(margin=dict(t=10, b=10, l=10, r=10),
        legend=dict(orientation='h', yanchor='bottom', y=-0.2),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=300)
    return pio.to_html(fig, full_html=False)


def make_feature_bar(detail):
    keys   = ['url_length', 'domain_length', 'path_length', 'num_dots',
              'num_hyphens', 'num_special_chars', 'query_string_length']
    labels = ['URL Len', 'Domain Len', 'Path Len', 'Dots', 'Hyphens', 'Special Chars', 'Query Len']
    vals   = [detail[k] for k in keys]
    fig = go.Figure(go.Bar(x=labels, y=vals, marker_color='#1976d2'))
    fig.update_layout(margin=dict(t=10, b=10, l=10, r=10),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        yaxis=dict(gridcolor='rgba(0,0,0,0.1)'), height=260)
    return pio.to_html(fig, full_html=False)


def make_gauge(score):
    fig = go.Figure(go.Indicator(
        mode='gauge+number', value=score,
        gauge={'axis': {'range': [0, 100]},
               'bar': {'color': '#e53935' if score >= 70 else '#fb8c00' if score >= 40 else '#43a047'},
               'steps': [{'range': [0, 40],  'color': '#c8e6c9'},
                         {'range': [40, 70],  'color': '#fff9c4'},
                         {'range': [70, 100], 'color': '#ffcdd2'}]},
        title={'text': 'Risk Score'}))
    fig.update_layout(margin=dict(t=30, b=10, l=20, r=20),
        paper_bgcolor='rgba(0,0,0,0)', height=240)
    return pio.to_html(fig, full_html=False)


def make_timeline(history):
    if not history:
        return ''
    h20 = history[-20:]
    timestamps = [h['timestamp'] for h in h20]
    scores     = [h['risk_score'] for h in h20]
    colors     = ['#e53935' if s >= 70 else '#fb8c00' if s >= 40 else '#43a047' for s in scores]
    fig = go.Figure(go.Scatter(x=timestamps, y=scores, mode='lines+markers',
        marker=dict(color=colors, size=8), line=dict(color='#1976d2', width=2)))
    fig.update_layout(margin=dict(t=10, b=10, l=10, r=10),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        yaxis=dict(range=[0, 100], title='Risk Score', gridcolor='rgba(0,0,0,0.1)'),
        xaxis=dict(title='Time'), height=260)
    return pio.to_html(fig, full_html=False)


@app.route('/')
def home():
    return render_template('index.html',
        pie_chart=make_pie_chart(scan_history),
        timeline_chart=make_timeline(scan_history),
        history=scan_history[-10:][::-1],
        total_scans=len(scan_history),
        phishing_count=sum(1 for h in scan_history if h['result'] == 'Phishing'),
        safe_count=sum(1 for h in scan_history if h['result'] == 'Legitimate'),
    )


@app.route('/check', methods=['POST'])
def check_url():
    url = request.form['url'].strip()
    if not url.startswith(('http://', 'https://')):
        url = 'http://' + url

    features, detail = extract_features(url)
    pred   = int(ensemble_model.predict(features)[0])
    m_name = 'Ensemble (RF + DT)'

    result  = 'Phishing' if pred == 1 else 'Legitimate'
    r_score = risk_score(detail, pred)
    r_level, r_color = risk_level(r_score)

    entry = {
        'url': url, 'result': result, 'model_used': m_name,
        'risk_score': r_score, 'risk_level': r_level,
        'timestamp': datetime.datetime.now().strftime('%H:%M:%S'),
        'detail': detail,
    }
    scan_history.append(entry)

    recs = []
    if not detail['https']:              recs.append('Warning: URL does not use HTTPS — data may not be encrypted.')
    if detail['has_ip_address']:         recs.append('Alert: Domain is an IP address — highly suspicious.')
    if detail['has_at_symbol']:          recs.append('Alert: "@" symbol detected — browser ignores everything before it.')
    if detail['has_suspicious_keyword']: recs.append('Warning: URL contains a suspicious keyword (login, verify, bank, etc.).')
    if detail['url_length'] > 100:       recs.append('Warning: URL is unusually long.')
    if detail['num_subdomains'] > 2:     recs.append('Warning: Multiple subdomains detected — common phishing technique.')
    if detail['num_hyphens'] > 3:        recs.append('Warning: Many hyphens in domain — often used to mimic legitimate sites.')
    if not recs:                         recs.append('No major red flags detected. Always stay cautious.')

    return render_template('index.html',
        result=result, model_used=m_name, model_choice='ensemble',
        url=url, detail=detail,
        risk_score=r_score, risk_level=r_level, risk_color=r_color,
        recommendations=recs,
        pie_chart=make_pie_chart(scan_history),
        feature_bar=make_feature_bar(detail),
        gauge_chart=make_gauge(r_score),
        timeline_chart=make_timeline(scan_history),
        history=scan_history[-10:][::-1],
        total_scans=len(scan_history),
        phishing_count=sum(1 for h in scan_history if h['result'] == 'Phishing'),
        safe_count=sum(1 for h in scan_history if h['result'] == 'Legitimate'),
    )


@app.route('/api/check', methods=['POST'])
def api_check():
    data = request.get_json()
    url  = (data.get('url') or '').strip()
    if not url:
        return jsonify({'error': 'URL required'}), 400
    if not url.startswith(('http://', 'https://')):
        url = 'http://' + url
    features, detail = extract_features(url)
    pred    = int(ensemble_model.predict(features)[0])
    r_score = risk_score(detail, pred)
    r_level, _ = risk_level(r_score)
    return jsonify({
        'url': url,
        'model': 'Ensemble (RF + DT)',
        'prediction': 'Phishing' if pred == 1 else 'Legitimate',
        'risk_score': r_score, 'risk_level': r_level, 'features': detail
    })


@app.route('/history/clear', methods=['POST'])
def clear_history():
    scan_history.clear()
    return jsonify({'status': 'cleared'})


@app.route('/bulk', methods=['GET', 'POST'])
def bulk_check():
    results = []
    if request.method == 'POST':
        urls   = [u.strip() for u in request.form.get('urls', '').splitlines() if u.strip()]
        m_name = 'Ensemble (RF + DT)'
        for url in urls[:50]:
            if not url.startswith(('http://', 'https://')):
                url = 'http://' + url
            try:
                f, d   = extract_features(url)
                pred   = int(ensemble_model.predict(f)[0])
                rs     = risk_score(d, pred)
                rl, rc = risk_level(rs)
                res    = 'Phishing' if pred == 1 else 'Legitimate'
                entry  = {'url': url, 'result': res, 'model_used': m_name,
                          'risk_score': rs, 'risk_level': rl, 'risk_color': rc}
                results.append(entry)
                scan_history.append({**entry,
                    'timestamp': datetime.datetime.now().strftime('%H:%M:%S'), 'detail': d})
            except Exception:
                results.append({'url': url, 'result': 'Error', 'model_used': m_name,
                                'risk_score': 0, 'risk_level': 'Unknown', 'risk_color': '#888'})
    return render_template('bulk.html', results=results)


if __name__ == '__main__':
    app.run(debug=True)
