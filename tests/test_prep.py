from prep import load, prepare, clean_text, area, report_card

def test_clean_text_keeps_negation():
    assert clean_text("It wasn't GOOD!! http://x.com 123") == "not good"

def test_area():
    assert area("https://www.zomato.com/hyderabad/x-gachibowli") == "Gachibowli"
    assert area("https://www.zomato.com/hyderabad/x") == "Not stated"

def test_prepare():
    r, m = load()
    d = prepare(r, m)
    assert d.Rating.between(1, 5).all()
    assert d.Cost.notna().all()          # every review matched a restaurant
    assert len(d) <= len(r.drop_duplicates())

def test_report_card():
    d = prepare(*load())
    t = report_card(d, d.Restaurant.iloc[0])
    assert t["This restaurant"].dropna().between(0, 1).all()
