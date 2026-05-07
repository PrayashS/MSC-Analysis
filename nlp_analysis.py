# Importing Libraries
import nltk
import pandas as pd
import matplotlib.pyplot as plt
import re
from textblob import TextBlob
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords

#  downlowad NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('punkt_tab', quiet=True)

print("=" * 60)
print("  NLP ANALYSIS — SOCIAL MEDIA PRIVACY POLICIES")
print("  MSc Research: User Consent and Data Privacy")
print("=" * 60)


# 1: load privacy policy text files

def load_policy(filename):
    try:
        with open(filename, 'r', encoding='cp1252') as f:
            text = f.read()
        print(f" Loaded: {filename} ({len(text)} characters)")
        return text
    except FileNotFoundError:
        print(f"File not found: {filename}")
        print(f"Make sure {filename} is in the same folder as this script")
        return ""
    except Exception as e:
        print(f"Error loading {filename}: {e}")
        return ""

facebook_policy  = load_policy("facebook_policy.txt")
instagram_policy = load_policy("instagram_policy.txt")
twitter_policy   = load_policy("twitter_policy.txt")

policies = {
    "Facebook":   facebook_policy,
    "Instagram":  instagram_policy,
    "X (Twitter)": twitter_policy
}

# Check all files loaded
if any(v == "" for v in policies.values()):
    print("\n One or more policy files failed to load.")
    print("   Please check your MSc Analysis folder and try again.")
    exit()


# 2: analysis functions


def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def count_words(text):
    words = word_tokenize(text)
    return len([w for w in words if w.isalpha()])

def count_sentences(text):
    return len(sent_tokenize(text))

def avg_word_length(text):
    words = [w for w in word_tokenize(text) if w.isalpha()]
    if not words:
        return 0
    return round(sum(len(w) for w in words) / len(words), 2)

def avg_sentence_length(text):
    sentences = sent_tokenize(text)
    words = [w for w in word_tokenize(text) if w.isalpha()]
    if not sentences:
        return 0
    return round(len(words) / len(sentences), 2)

def count_syllables(word):
    word = word.lower()
    vowels = "aeiouy"
    count = 0
    prev_vowel = False
    for char in word:
        is_vowel = char in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    if word.endswith('e'):
        count -= 1
    return max(1, count)

def flesch_kincaid_grade(text):
    sentences = sent_tokenize(text)
    words = [w for w in word_tokenize(text) if w.isalpha()]
    if not sentences or not words:
        return 0
    total_syllables = sum(count_syllables(w) for w in words)
    fk = (0.39 * (len(words) / len(sentences))) + \
         (11.8 * (total_syllables / len(words))) - 15.59
    return round(fk, 2)

def flesch_reading_ease(text):
    sentences = sent_tokenize(text)
    words = [w for w in word_tokenize(text) if w.isalpha()]
    if not sentences or not words:
        return 0
    total_syllables = sum(count_syllables(w) for w in words)
    ease = 206.835 - (1.015 * (len(words) / len(sentences))) - \
           (84.6 * (total_syllables / len(words)))
    return round(ease, 2)

def sentiment_analysis(text):
    blob = TextBlob(text)
    return round(blob.sentiment.polarity, 4), round(blob.sentiment.subjectivity, 4)

def privacy_keyword_frequency(text):
    keywords = [
        "consent", "data", "personal", "share", "sell",
        "third party", "third-party", "collect", "process",
        "delete", "right", "gdpr", "opt out", "opt-out",
        "advertising", "profile", "tracking", "location",
        "cookies", "transfer"
    ]
    text_lower = text.lower()
    freq = {kw: text_lower.count(kw) for kw in keywords}
    return dict(sorted(freq.items(), key=lambda x: x[1], reverse=True))

def passive_voice_count(text):
    patterns = [
        r'\bis\s+\w+ed\b', r'\bare\s+\w+ed\b',
        r'\bwas\s+\w+ed\b', r'\bwere\s+\w+ed\b',
        r'\bwill be\s+\w+ed\b', r'\bmay be\s+\w+ed\b'
    ]
    return sum(len(re.findall(p, text.lower())) for p in patterns)

def transparency_score(keyword_freq, passive_count, fk_grade):
    score = 10
    if fk_grade > 16:   score -= 3
    elif fk_grade > 12: score -= 2
    elif fk_grade > 8:  score -= 1
    if passive_count > 100:  score -= 2
    elif passive_count > 50: score -= 1
    if keyword_freq.get("consent", 0) > 10: score += 1
    if keyword_freq.get("right", 0) > 10:   score += 1
    if keyword_freq.get("delete", 0) > 5:   score += 0.5
    return round(min(max(score, 0), 10), 1)


# 3: Running analysis on all three platforms


print("\n" + "=" * 60)
print("  RUNNING ANALYSIS...")
print("=" * 60)

results = []

for platform, policy_text in policies.items():
    print(f"\n--- Analysing: {platform} ---")
    text = clean_text(policy_text)

    word_count     = count_words(text)
    sentence_count = count_sentences(text)
    avg_word_len   = avg_word_length(text)
    avg_sent_len   = avg_sentence_length(text)
    fk_grade       = flesch_kincaid_grade(text)
    reading_ease   = flesch_reading_ease(text)
    polarity, subj = sentiment_analysis(text)
    keyword_freq   = privacy_keyword_frequency(text)
    passive_count  = passive_voice_count(text)
    transp_score   = transparency_score(keyword_freq, passive_count, fk_grade)

    print(f"  Word Count:           {word_count}")
    print(f"  Sentence Count:       {sentence_count}")
    print(f"  Avg Word Length:      {avg_word_len} characters")
    print(f"  Avg Sentence Length:  {avg_sent_len} words")
    print(f"  FK Grade Level:       {fk_grade} (GDPR target: ≤8)")
    print(f"  Reading Ease:         {reading_ease}/100 (target: ≥60)")
    print(f"  Sentiment Polarity:   {polarity}")
    print(f"  Subjectivity:         {subj}")
    print(f"  Passive Voice Count:  {passive_count}")
    print(f"  Transparency Score:   {transp_score}/10")
    print(f"  Top Keywords:")
    for kw, count in list(keyword_freq.items())[:5]:
        print(f"    '{kw}': {count} times")

    results.append({
        "Platform":            platform,
        "Word Count":          word_count,
        "Sentence Count":      sentence_count,
        "Avg Word Length":     avg_word_len,
        "Avg Sentence Length": avg_sent_len,
        "FK Grade Level":      fk_grade,
        "Reading Ease Score":  reading_ease,
        "Sentiment Polarity":  polarity,
        "Subjectivity":        subj,
        "Passive Voice Count": passive_count,
        "Transparency Score":  transp_score
    })


# 4: Save results in table

df = pd.DataFrame(results)
df.set_index("Platform", inplace=True)
print("\n\n" + "=" * 60)
print("  COMPARISON TABLE")
print("=" * 60)
print(df.to_string())
df.to_csv("nlp_analysis_results.csv")
print("\n Results saved to: nlp_analysis_results.csv")


# 5: charts

platforms = [r["Platform"] for r in results]
fk_grades = [r["FK Grade Level"] for r in results]
ease      = [r["Reading Ease Score"] for r in results]
transp    = [r["Transparency Score"] for r in results]
polarity  = [r["Sentiment Polarity"] for r in results]
passive   = [r["Passive Voice Count"] for r in results]
colours   = ["#1877F2", "#E1306C", "#1DA1F2"]

#  Chart 1: FK Grade Level 
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(platforms, fk_grades, color=colours, edgecolor='black', width=0.5)
ax.axhline(y=8,  color='red',    linestyle='--', linewidth=1.5, label='GDPR Target (Grade 8)')
ax.axhline(y=12, color='orange', linestyle='--', linewidth=1.5, label='Secondary School (Grade 12)')
ax.set_title('Flesch-Kincaid Grade Level — Privacy Policies\n(Higher = Harder to Read)',
             fontsize=13, fontweight='bold')
ax.set_ylabel('Grade Level Required')
ax.set_ylim(0, max(fk_grades) + 5)
for bar, val in zip(bars, fk_grades):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f'Grade {val}', ha='center', fontsize=11, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig("nlp_chart1_fk_grade.png", dpi=150, bbox_inches='tight')
plt.show()
print(" NLP Chart 1 saved: nlp_chart1_fk_grade.png")

#  Chart 2: Reading Ease 
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(platforms, ease, color=colours, edgecolor='black', width=0.5)
ax.axhline(y=60, color='green', linestyle='--', linewidth=1.5, label='Plain Language Target (60+)')
ax.set_title('Flesch Reading Ease Score — Privacy Policies\n(Higher = Easier to Read)',
             fontsize=13, fontweight='bold')
ax.set_ylabel('Reading Ease Score (0–100)')
ax.set_ylim(0, 100)
for bar, val in zip(bars, ease):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            str(val), ha='center', fontsize=11, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig("nlp_chart2_reading_ease.png", dpi=150, bbox_inches='tight')
plt.show()
print(" NLP Chart 2 saved: nlp_chart2_reading_ease.png")

#  Chart 3: Transparency Score 
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(platforms, transp, color=colours, edgecolor='black', width=0.5)
ax.axhline(y=7, color='green', linestyle='--', linewidth=1.5, label='Acceptable Threshold (7/10)')
ax.set_title('Transparency Score by Platform\n(Higher = More Transparent)',
             fontsize=13, fontweight='bold')
ax.set_ylabel('Transparency Score (out of 10)')
ax.set_ylim(0, 10)
for bar, val in zip(bars, transp):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
            f'{val}/10', ha='center', fontsize=11, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig("nlp_chart3_transparency.png", dpi=150, bbox_inches='tight')
plt.show()
print("NLP Chart 3 saved: nlp_chart3_transparency.png")

#  Chart 4: Sentiment Polarity 
fig, ax = plt.subplots(figsize=(8, 5))
bar_colours = ['green' if p >= 0 else 'red' for p in polarity]
bars = ax.bar(platforms, polarity, color=bar_colours, edgecolor='black', width=0.5)
ax.axhline(y=0, color='black', linewidth=1)
ax.set_title('Sentiment Polarity — Privacy Policies\n(Positive = User Friendly Language)',
             fontsize=13, fontweight='bold')
ax.set_ylabel('Polarity Score (-1 to +1)')
ax.set_ylim(-0.5, 0.5)
for bar, val in zip(bars, polarity):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.01 if val >= 0 else bar.get_height() - 0.03,
            str(val), ha='center', fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig("nlp_chart4_sentiment.png", dpi=150, bbox_inches='tight')
plt.show()
print("NLP Chart 4 saved: nlp_chart4_sentiment.png")

# -Chart 5: Passive Voice 
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(platforms, passive, color=colours, edgecolor='black', width=0.5)
ax.set_title('Passive Voice Usage — Privacy Policies\n(Higher = Less Clear About Responsibility)',
             fontsize=13, fontweight='bold')
ax.set_ylabel('Number of Passive Voice Instances')
for bar, val in zip(bars, passive):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            str(val), ha='center', fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig("nlp_chart5_passive_voice.png", dpi=150, bbox_inches='tight')
plt.show()
print("NLP Chart 5 saved: nlp_chart5_passive_voice.png")

#  Chart 6: Keyword Frequency 
top_keywords = ["consent", "data", "share", "collect",
                "third party", "delete", "right", "advertising"]
keyword_data = {}
for platform, policy_text in policies.items():
    text = clean_text(policy_text)
    freq = privacy_keyword_frequency(text)
    keyword_data[platform] = [freq.get(kw, 0) for kw in top_keywords]

x = range(len(top_keywords))
width = 0.25
fig, ax = plt.subplots(figsize=(12, 6))
for i, (platform, colour) in enumerate(zip(platforms, colours)):
    ax.bar([p + i * width for p in x], keyword_data[platform],
           width=width, label=platform, color=colour, edgecolor='black')
ax.set_title('Privacy Keyword Frequency by Platform',
             fontsize=13, fontweight='bold')
ax.set_ylabel('Number of Occurrences')
ax.set_xticks([p + width for p in x])
ax.set_xticklabels(top_keywords, rotation=15, ha='right')
ax.legend()
plt.tight_layout()
plt.savefig("nlp_chart6_keywords.png", dpi=150, bbox_inches='tight')
plt.show()
print("NLP Chart 6 saved: nlp_chart6_keywords.png")


# 6: findings summary

print("\n\n" + "=" * 60)
print("  NLP FINDINGS SUMMARY")
print("=" * 60)

for r in results:
    p  = r["Platform"]
    fk = r["FK Grade Level"]
    es = r["Reading Ease Score"]
    ts = r["Transparency Score"]
    po = r["Sentiment Polarity"]
    pa = r["Passive Voice Count"]

    print(f"\n{p}:")
    print(f"  FK Grade Level  : {fk} — ", end="")
    if fk > 12: print("Above secondary school level — difficult for average user")
    elif fk > 8: print("Above GDPR recommended level")
    else: print("Within GDPR plain language recommendation")

    print(f"  Reading Ease    : {es}/100 — ", end="")
    if es < 30:   print("Very difficult — university level required")
    elif es < 60: print("Difficult — many users will struggle")
    else:         print("Acceptable for general public")

    print(f"  Transparency    : {ts}/10 — ", end="")
    if ts < 5:   print("Low transparency")
    elif ts < 7: print("Moderate transparency")
    else:        print("Relatively transparent")

    print(f"  Sentiment       : {po} — ", end="")
    if po > 0.1:   print("Mildly positive")
    elif po < -0.1: print("Mildly negative")
    else:           print("Neutral/legal tone")

    print(f"  Passive Voice   : {pa} instances")

print("\n" + "=" * 60)
print("  NLP ANALYSIS COMPLETE")
print("  All 6 charts saved as PNG files")
print("  Results saved to: nlp_analysis_results.csv")
print("=" * 60)