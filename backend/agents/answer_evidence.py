"""Conservative relevance checks for structured episode follow-ups."""
import re

_TIME = re.compile(
    r"\b(?:vor (?:etwa |ungefähr )?\w+(?:\s+und\s+\w+)? (?:tag(?:en)?|woche(?:n)?|monat(?:en)?|jahr(?:en)?)"
    r"|(?:letzten?|diesen?|kommenden?) (?:montag|dienstag|mittwoch|donnerstag|freitag|samstag|sonntag|monat)"
    r"|(?:letzte[rn]?|diese[rn]?) (?:woche|jahr)"
    r"|(?:\d{1,2}\.\s+)?(?:januar|februar|märz|april|mai|juni|juli|august|september|oktober|november|dezember)(?:\s+\d{4})?"
    r"|(?:montag|dienstag|mittwoch|donnerstag|freitag|samstag|sonntag)"
    r"|heute|gestern|vorgestern|weihnachten|neujahr|ostern|(?:20|19)\d{2})\b"
    r"|\b\d{1,2}[./]\d{1,2}(?:[./]\d{2,4})?\b",
    re.IGNORECASE,
)
_START = re.compile(r"\b(?:begann|beginn|angefangen|anfing|ging los|seit|gestartet)\b", re.IGNORECASE)
_END = re.compile(r"\b(?:endete|ende|vorbei|aufgehört|hörte auf|abgeklungen|besser wurde)\b", re.IGNORECASE)
_ONGOING = re.compile(
    r"\b(?:bis heute|bis jetzt(?=\s*(?:ungefähr\s*)?(?:[.,!?]|$))|"
    r"läuft noch(?!\s+nicht)|hält (?:noch )?an|dauert (?:noch )?an|"
    r"ist noch nicht vorbei|immer noch)\b",
    re.IGNORECASE,
)
_RANGE = re.compile(r"\b(?:von|vom)\b(.+?)\bbis\b(.+)", re.IGNORECASE | re.DOTALL)
_COMPARISON = re.compile(
    r"\b(?:anders|unverändert|unterschied\w*|verändert|veränderung|normalerweise|üblich\w*"
    r"|gewohnt\w*|sonst|wie immer|statt|zum vergleich|im vergleich|gegensatz)\b",
    re.IGNORECASE,
)
_AFFIRM_OR_DENY = re.compile(r"^\s*(?:ja|nein)\b", re.IGNORECASE)
_DATE_CLARIFICATION = "Ein ungefährer Beginn und ein ungefähres Ende reichen aus. Sie können auch sagen, dass die Phase noch andauert."
_BASELINE_CLARIFICATION = "Es geht um den Vergleich mit Ihrem üblichen Befinden oder Verhalten."


_SAME_MONTH_RANGE = re.compile(
    r"\b(?:[1-9]|[12]\d|3[01])\.?\s*(?:bis(?: zum)?|–|-)\s*(?:[1-9]|[12]\d|3[01])\.\s*(?:"
    r"januar|februar|märz|april|mai|juni|juli|august|september|oktober|november|dezember|(?:dieses|letzten|vorigen|vergangenen) monats|\d{1,2}\.)",
    re.IGNORECASE)


def _has_episode_bounds(text: str) -> bool:
    if _SAME_MONTH_RANGE.search(text):
        return True
    time_mentions = list(_TIME.finditer(text))
    if not time_mentions:
        return False
    if _ONGOING.search(text):
        return bool(_TIME.search(_ONGOING.sub(" ", text)))
    if len(time_mentions) < 2:
        return False
    if _START.search(text) and _END.search(text):
        return True
    if span := _RANGE.search(text):
        return bool(_TIME.search(span[1]) and _TIME.search(span[2]))
    # Short answers can give a range without an explicit “von”.
    between = text[time_mentions[0].end():time_mentions[-1].start()]
    return bool(re.fullmatch(r"\s*(?:bis(?: zum)?|und|[–-])\s*", between, re.IGNORECASE))


def missing_episode_evidence(item: dict, answers: list[str]) -> tuple[str, str] | None:
    """Return a reason and a short clarification when an advancing answer lacks a required detail."""
    if item.get("date_range_from") and not _has_episode_bounds(" ".join(answers)):
        return "missing_episode_bounds", _DATE_CLARIFICATION
    latest = answers[-1] if answers else ""
    if (item.get("compares_with_baseline") and _TIME.search(latest)
            and not (_COMPARISON.search(latest) or _AFFIRM_OR_DENY.search(latest))):
        return "timeline_without_baseline_comparison", _BASELINE_CLARIFICATION
    return None


# --- Duration of low mood (D_LOW_MOOD, printed page 45) ----------------------
_FEW_DAYS = re.compile(r"\b(?:ein paar|paar|wenige|einige)\s+tage\b", re.IGNORECASE)
_FEW_SAD_DAYS = re.compile(
    r"(?<!bis auf )(?<!außer )(?<!ein )\b(?:ein paar|paar|wenige|einige)\s+tage\s+(?:(?:lang|sehr|richtig|so|war ich|echt|total|ziemlich|recht|etwas)\s+)*(?:traurig|niedergeschlagen|deprimiert|bedrückt|down)\b"
    r"|\b(?:traurig|niedergeschlagen|deprimiert|bedrückt|down)\s+(?:(?:war|bin|ich|aber|eigentlich)\s+){0,4}(?:nur\s+)?(?:ein paar|paar|wenige|einige)\s+tage\b",
    re.IGNORECASE,
)
_HEDGE = re.compile(r"\b(?:mehr als|mindestens|wenigstens|über (?:ein )?(?:paar|einige|wenige)|länger|aber|vielleicht|möglicherweise|eventuell|länger als)\b", re.IGNORECASE)
# Time references say when something happened, not how long it lasted.
_TIME_REFERENCE = re.compile(
    r"\bvor\s+(?:(?:etwa|ungefähr|über|mehr als)\s+)?(?:\w+\s+){1,2}?(?:tagen|wochen?|monat(?:en)?|jahr(?:en)?)\b"
    r"|\b(?:in|während)\s+(?:de[rn]\s+)?(?:letzte|diese|vorige|vergangene)[rnms]?\s+(?:\w+\s+)?"
    r"(?:tagen?|wochen?|monat(?:e|en|s)?|jahr(?:e|en|s)?)\b"
    r"|\b(?:letzte|diese|vorige|vergangene)[rnms]?\s+(?:woche|monat|jahr)\b"
    r"|\bim\s+(?:letzten|vergangenen|vorigen)\s+(?:monat|jahr)\b",
    re.IGNORECASE,
)
_LONGER = re.compile(
    r"\b(?:\w*(?:wochen|monate|jahre)lang|\w+\s+(?:wochen?|monate?n?|jahre?n?)|(?:1[4-9]|[2-9]\d|\d{3,}|vierzehn|fünfzehn|sechzehn|siebzehn|achtzehn|neunzehn|\w*(?:zig|ßig|hundert))\s+tagen?)\b", re.IGNORECASE,
)
_CONTRAST = re.compile(
    r"\b(?:bis auf|außer|abgesehen von|okay|ok|normal|besser|gut|gute|fröhlich\w*|froh|glücklich\w*|zufrieden\w*|heiter|sonst|ansonsten|ausnahme\w*|unterbroch\w*|pause|wieder|dauernd|ständig|durchgehend|meistens|immer|seit)\b",
    re.IGNORECASE,
)


_LOW_MOOD_WORDS = re.compile(
    r"\b(?:\w*traurig\w*|niedergeschlagen\w*|deprimiert\w*|bedrückt\w*|down|am boden|verzweifelt\w*)\b", re.IGNORECASE)
_LASTING = re.compile(r"\b(?:jeden tag|täglich|tagtäglich|ganze[nrms]?|gesamte[nrms]?|vo[nm] [\w.]+(?: \w+)? bis)\b", re.IGNORECASE)
_ONLY_DURATION = re.compile(
    r"\s*(?:(?:ja|das|es|war|waren|ging|dauerte|hielt|an|nur|so|etwa|ungefähr|höchstens|für|lang|immer|mal)\s+)*"
    r"(?:ein paar|paar|wenige|einige)\s+tage(?:\s+(?:lang|an|so))?\s*", re.IGNORECASE)


# "Höchstens drei Tage." – up to 13 days are shorter than two weeks.
_ONLY_DAYS = re.compile(
    r"(?:(?:ja|nein|naja|also)[,. ]+)?(?:(?:das (?:war|waren|ging|dauerte)|es (?:war|waren|ging|dauerte)|nur|höchstens|maximal|vielleicht|etwa|so|mal) )*"
    r"(?:ein(?:en)?|zwei|drei|vier|fünf|sechs|sieben|acht|neun|zehn|elf|zwölf|dreizehn|[1-9]|1[0-3]) tage?(?: lang| am stück)?", re.IGNORECASE)
_UNDER_TWO_WEEKS = re.compile(
    r"\b(?:zwei|drei|vier|fünf|sechs|sieben|acht|neun|zehn|elf|zwölf|dreizehn|[2-9]|1[0-3]) tage\b", re.IGNORECASE)
# The days are only one part of the story: a longer or lasting phase may follow.
_MORE_THAN_THE_DAYS = re.compile(
    r"\b(?:noch|heute|erst|dann|danach|später|daraufhin|hält|dauert|winter|sommer|frühling|frühjahr|herbst)\b", re.IGNORECASE)


def _days_are_the_low_mood(reply: str, rest: str) -> bool:
    """"Tieftraurig und ein paar Tage krankgeschrieben": those days say nothing about the low mood."""
    if _LASTING.search(reply) or len(_LOW_MOOD_WORDS.findall(reply)) > 1:
        return False
    if sum(len(sentence.split()) > 3 for sentence in re.split(r"[.!?;]+", reply)) > 1:
        return False  # another sentence may describe another, longer phase
    return bool(_FEW_SAD_DAYS.search(reply)) or any(
        _ONLY_DURATION.fullmatch(part) for part in re.split(r"[,.;:!?]+|\bund\b", rest, flags=re.IGNORECASE))


def low_mood_duration(reply: str) -> str | None:
    """
    Compare a reply that mentions "a few days" with the two-week minimum.

    "short"    – a few days is the only duration given.
    "conflict" – a few days is mentioned, but it may describe a break or a relapse.
    None       – no such mention, or a longer duration is stated: the judgment stands.
    """
    if _ONLY_DAYS.fullmatch(" ".join(reply.split()).rstrip(".! ")):
        return "short"
    if not _FEW_DAYS.search(reply) and _UNDER_TWO_WEEKS.search(_TIME_REFERENCE.sub(" ", reply)) and not _LONGER.search(reply):
        return "conflict"  # "Die längste Zeit waren fünf Tage am Stück"
    if not _FEW_DAYS.search(reply) or _HEDGE.search(reply):
        return None
    if _MORE_THAN_THE_DAYS.search(reply):
        return "conflict"
    rest = _TIME_REFERENCE.sub(" ", reply)
    if _LONGER.search(rest):
        # "Nur ein paar Tage traurig und 24 Tage müde": the long period may belong to something else.
        return "conflict" if _FEW_SAD_DAYS.search(reply) else None
    # "In den letzten drei Wochen ... ein paar Tage": the days can be the bad or the good ones.
    period = _TIME_REFERENCE.search(reply)
    if period and not period[0].lower().startswith("vor ") and _LONGER.search(period[0]) and re.search(
            r"\b(?:wochen|monaten?|jahren?)\b", period[0], re.IGNORECASE):
        return "conflict"
    # "Nur ein paar Tage nicht traurig" describes the good days, not the bad ones.
    reversed_meaning = re.search(r"\b(?:nicht|kein\w*|ohne)\b", rest, re.IGNORECASE)
    if _CONTRAST.search(rest) or reversed_meaning or not _days_are_the_low_mood(reply, rest):
        return "conflict"
    return "short"


# --- A reply that is nothing but a denial ------------------------------------
_FILLER = re.compile(
    r"\b(?:zum glück|gott sei dank|eigentlich|bisher|bislang|bei mir|in meinem (?:ganzen )?leben|von mir|auf mich|persönlich|"
    r"noch|also|naja|auch|jemals|soweit ich weiß)\b", re.IGNORECASE)
_IT = r"(?:das|dies|so ?was|so etwas|so eine (?:\w+ )?(?:phase|zeit|zeitspanne)|eine (?:solche|derartige) (?:phase|zeit|zeitspanne)|solche (?:phasen|zeiten))"
_STATE = r"(?:traurig|niedergeschlagen|deprimiert|gereizt|reizbar|euphorisch|aufgedreht|überdreht)"
_DENIAL_UNIT = (
    r"(?:nein|nee|nö|nie|niemals|(?:gar|überhaupt|absolut|definitiv) nicht|keineswegs|nicht dass ich wüsste|im gegenteil"
    rf"|{_IT} (?:kenne?|kannte|hatte|habe|hab) ich (?:so )?(?:nicht|nie)(?: (?:gehabt|erlebt))?"
    rf"|{_IT} (?:war|ist|gab es|gab's|trifft|traf|stimmt)(?: es)? (?:nicht|nie)(?: (?:so|zu|der fall|vor|vorgekommen|passiert))?"
    rf"|(?:kenne|hatte|habe|hab) ich (?:{_IT} )?(?:nicht|nie)(?: (?:gehabt|erlebt))?|ich (?:kenne|hatte|habe|hab) {_IT} (?:nicht|nie)(?: (?:gehabt|erlebt))?"
    rf"|(?:ich hatte |hatte ich |es gab |gab es )?keine (?:solche|derartige) (?:phase|zeit|zeitspanne)"
    rf"|so (?:extrem |richtig |total )?(?:{_STATE}|gut drauf|gut gelaunt|extrem|lange)(?: am stück)? "
    r"(?:war (?:ich|es) |kenne? ich das |hatte ich das )?(?:nicht|nie)"
    rf"|ich war (?:nicht|nie) (?:so )?{_STATE}"
    rf"|(?:das )?(?:kann|muss) ich (?:klar |eindeutig |sicher )?verneinen|{_IT} ist mir fremd|{_IT} ist mir erspart geblieben|ist mir {_IT} erspart geblieben"
    r"|ich habe (?:nicht|nie) (?:das|mein) interesse verloren|ich habe (?:das|mein) interesse (?:nicht|nie) verloren"
    r"|ich habe nichts (?:davon )?aufgegeben)"
)
_NOT_LAST_MONTH_UNIT = (
    r"(?:(?:im |in diesem |diesen )?(?:letzten |vergangenen )?monat (?:war das |hatte ich das )?nicht(?: mehr)?(?: so| der fall)?"
    r"|in den letzten (?:vier|4) wochen nicht(?: mehr)?"
    r"|(?:das hatte ich |das war )?seit (?:vielen |einigen |mehreren |zwei |drei |vier |fünf |einem halben |einem )?(?:monaten|jahren|jahr|ewigkeiten|langem) nicht mehr"
    r"|(?:das ist |ist |das war )?(?:schon )?(?:lange|längst|seit (?:vielen )?jahren) vorbei"
    r"|(?:das |das letzte mal |das letzte mal war |das ist |das letzte mal ist |ist )+(?:schon |bestimmt )*(?:jahre|monate|ewig|lange) her)"
)


# "So traurig war ich noch nie" can also mean: now more than ever.
# Any adjective counts unless the reply starts with a no; "so etwas", "so eine Phase" and "so lange" stay denials.
_SO = r"so (?!(?:etwas|was|ein|eine[nrsm]?|lange?)\b)\w+"
_WORST_EVER = re.compile(
    r"\bso (?:\w+ )?(?:traurig|niedergeschlagen|deprimiert|gereizt)\b.*\bnoch nie\b|"
    rf"^(?!\W*(?:nein|nee|nö)\b).*(?:\b{_SO}\b.*\bnoch nie(?:mals)?\b|\bnoch nie(?:mals)?\b.*\b{_SO})", re.IGNORECASE)
# After a denied phase only a feeling that the question does not ask about may follow.
_OTHER_FEELING = re.compile(
    r"\s*(?:aber )?ich (?:bin|fühle? mich) (?:(?:aber|nur|halt|eben|einfach|gerade|im moment|momentan|zurzeit|manchmal|oft|sehr|etwas|"
    r"ein bisschen|ziemlich|so|richtig|wirklich|echt|total) )*(?:allein|alleine|einsam|gestresst|im stress|nervös|angespannt|überfordert|überarbeitet)", re.IGNORECASE)
_WHOLE_PHASE = re.compile(r"\bso (?:eine phase|etwas|was)\b|\bsowas\b", re.IGNORECASE)


def clear_denial(reply: str, current: bool = False) -> bool:
    """
    True only if the whole reply is a denial and says nothing else.

    A denial inside a longer reply proves little: "drei Wochen sehr traurig, das
    habe ich keinem erzählt". Such a reply is confirmed once before it counts.
    """
    if "?" in reply:
        return False
    if _WORST_EVER.search(reply):
        return False
    first, *rest = re.split(r"(?<=[.!])\s+", reply.strip())
    if rest and not current and _WHOLE_PHASE.search(first) and clear_denial(first) and _OTHER_FEELING.fullmatch(
            " ".join(rest).rstrip(".! ")):
        # "Nein, so eine Phase hatte ich nie. Ich fühle mich aber allein." – the question is answered.
        return True
    text = re.sub(r"\bim letzten\b", "im letzten", " ".join(re.sub(r"[^\w\s']", " ", reply.casefold()).split()))
    text = " ".join(_FILLER.sub(" ", text).split())
    unit = rf"(?:{_DENIAL_UNIT}|{_NOT_LAST_MONTH_UNIT})" if current else _DENIAL_UNIT
    return bool(re.fullmatch(rf"{unit}(?: (?:und )?{unit})*", text))


# --- Loss of interest (D_LOSS_INTEREST, printed page 45) ----------------------
# "Nein, mir macht gar nichts mehr Freude" starts with a no and means yes.
_LOST_ALL_INTEREST = re.compile(
    r"(?:nein[,.! ]+)?(?:(?:mir )?(?:macht|machte|bereitet|bereitete) (?:mir )?(?:einfach |eigentlich |im moment |gerade |wirklich )*"
    r"(?:gar |überhaupt )?nichts mehr (?:freude|spaß)|(?:gar |überhaupt )?nichts (?:macht|machte|bereitet|bereitete) mir "
    r"(?:mehr|noch) (?:freude|spaß)|mich interessier(?:t|te) (?:einfach |eigentlich |gerade |wirklich )*(?:gar |überhaupt )?nichts mehr|"
    r"ich (?:habe|hatte) an (?:gar |überhaupt )?nichts mehr (?:freude|spaß|interesse))", re.IGNORECASE,
)


# Words of loss in a reply read as "nein": the reading may be reversed.
_WORDS_OF_LOSS = re.compile(
    r"\b(?:nichts mehr|nicht mehr|keine?n? \w*\s?(?:freude|spaß|lust|interesse|antrieb)\w*|kaum (?:noch|etwas|was)|egal|gleichgültig|"
    r"lustlos|freudlos|sinnlos|leer|verloren|aufgegeben|aufgehört)\b", re.IGNORECASE,
)


def mentions_lost_interest(reply: str) -> bool:
    return bool(_WORDS_OF_LOSS.search(reply))


def lost_all_interest(reply: str) -> bool:
    """True only if the whole reply says that nothing gives interest or joy any more."""
    return bool(_LOST_ALL_INTEREST.fullmatch(" ".join(reply.split()).rstrip(".! ")))


# --- Details that a compound question asks for -------------------------------
# A printed question may ask for a detail ("War das fast jeden Tag der Fall?"). If a free reply
# already states it, it is not asked again. A detail counts only when the whole reply is understood
# word by word: every word is on a short list. One unknown word, and the printed question is asked.
# So these lists can only cost an extra question, never lose one. Do not widen them with patterns
# that skip words ("Meine Frau fragt mich jeden Tag, ob ich müde bin").
_FREQUENCY = re.compile(
    r"\b(?:(?:fast|beinahe|nahezu|nicht|so gut wie) )?(?:(?:jede[nrs]?|alle) (?:einzelnen )?(?:tage?|nacht|nächte|morgen|abend)|"
    r"täglich|tagtäglich|ständig|dauernd|durchgehend|immer(?! (?:weniger|mehr|wieder|noch|schlechter|schlimmer)\b)|meistens|die ganze zeit|an den meisten tagen|"
    r"manchmal|selten|gelegentlich|ab und zu|hin und wieder|nur an (?:ein paar|einzelnen|wenigen) tagen|"
    r"(?:ein|zwei|drei|vier|fünf|sechs|\d+)(?:-| )?mal (?:pro|in der|die) woche)\b", re.IGNORECASE)
_PLAIN_WORDS = frozenset(
    "ja ich mir mich habe hab hatte war bin ist fühlte fühle gefühlt es das so dies dabei der fall bei und zwar auch eigentlich "
    "leider wirklich sehr total völlig ziemlich richtig extrem etwas nur einfach quasi echt praktisch schon damals dann in dieser "
    "zeit phase ging geht konnte kann lag stundenlang lange genau eben halt also".split())
# The symptom of each printed question, always in its troubled form ("wenig Energie", not "viel Energie").
_LITTLE = r"(?:kein|keine|keinen|kaum|wenig|weniger|nicht|nichts|schlecht|schwer|zu viel|viel mehr|mehr)"
_SYMPTOM = {
    "APPETITE": rf"{_LITTLE} (?:appetit|hunger|gegessen|essen)|appetitlos|heißhunger",
    "SLEEP": rf"wach|wach gelegen|schlaflos|{_LITTLE} (?:geschlafen|schlafen|einschlafen|eingeschlafen|durchschlafen|durchgeschlafen|schlaf)",
    "MOTOR": r"unruhig|nervös|zappelig|rastlos|aufgeregt|hibbelig|getrieben|verlangsamt|langsamer|nicht (?:stillsitzen|stillhalten|still sitzen)",
    "ENERGY": r"müde|erschöpft|energielos|kraftlos|antriebslos|schlapp|kaputt|ausgelaugt|matt|"
              r"(?:kein|keine|keinen|kaum|wenig|weniger) (?:energie|kraft|antrieb)",
    "GUILT": r"schuldig|mitschuldig|schuldgefühle|wertlos|(?:ein )?schlechtes gewissen|gewissensbisse|(?:selbst)?vorwürfe(?: gemacht)?",
    "FOCUS": rf"{_LITTLE} (?:konzentrieren|denken|entscheiden)|unkonzentriert|vergesslich",
}
_CLAUSE_BORDER = re.compile(r"[.!?;,:]+|\s[-–]\s|\b(?:und|aber|weil|denn|obwohl|wobei|trotzdem)\b", re.IGNORECASE)


_PARTS = re.compile(r"[.!;,:]+|\s[-–]\s|\bund\b|(?=\b(?:aber|weil|denn|obwohl|wobei|trotzdem)\b)", re.IGNORECASE)
_REASON_CLAUSE = re.compile(r"\s*(?:weil|denn|obwohl|da)\b", re.IGNORECASE)


def _states_frequency(answer: str, item_id: str) -> bool:
    """
    True for "ich war jeden Tag müde" and "das war jeden Tag so".

    Beside the frequency only plain words, the symptom, "meine Frau hat das bemerkt" and a reason
    may stand. "Immer müde, aber nur nach der Nachtschicht", "Ich hatte Stress. Jeden Tag." and
    "Jeden Tag? Ich weiß es nicht." all lead to the printed question.
    """
    if "?" in answer:
        return False
    parts = [" ".join(part.split()) for part in _PARTS.split(answer)]
    understood = [_only_about_the_symptom(part, item_id) or bool(_NOTICED.fullmatch(part)) for part in parts]
    return any(known and _FREQUENCY.search(part) for known, part in zip(understood, parts)) and all(
        known or _REASON_CLAUSE.match(part) or _names_guilt_reason(part) for known, part in zip(understood, parts))


def _only_about_the_symptom(clause: str, item_id: str) -> bool:
    """True if the clause holds nothing but the symptom, a frequency and plain words."""
    rest = " ".join(_FREQUENCY.sub(" ", re.sub(r"\baber\b", " ", clause.casefold())).split())
    symptom = _SYMPTOM.get(item_id.rsplit("_", 1)[-1])
    if symptom:
        rest = re.sub(rf"\b(?:{symptom})\b", " ", rest)
    return set(re.findall(r"\w+", rest)) <= _PLAIN_WORDS


# Somebody else has to be the one who notices, and it has to be a fact, not a hope or a guess.
_OTHERS = (r"(?:(?:meine?[mnr]?|unsere?[mnr]?|die|der|den) )?(?:frau|mann|partner(?:in)?|freund(?:in|e|en|innen)?|schwester|bruder|mutter|"
           r"vater|eltern|kolleg(?:e|en|in|innen)|chef(?:in)?|familie|kinder[n]?|tochter|sohn|andere[nr]?|leute[n]?|alle[n]?|jede[rm]|"
           r"niemand(?:em)?|keine[rm])")
_NOTICED = re.compile(
    rf"(?:{_OTHERS} (?:hat|haben) (?=(?:\w+ )*(?:das|es|darauf)\b)(?:(?:das|es|mich|mir|darauf|auch|oft|sofort|schon|nicht) )*(?:bemerkt|gemerkt|angemerkt|angesprochen)|"
    rf"(?:das|es) (?:hat|haben) (?:(?:auch|sogar|schon) )*{_OTHERS} (?:(?:auch|sofort|schon) )*(?:bemerkt|gemerkt)|"
    rf"(?:das|es) ist (?:(?:auch|sogar|schon) )*{_OTHERS} (?:(?:auch|sofort|schon) )*aufgefallen|"
    rf"{_OTHERS} ist (?:das|es) (?:(?:auch|sofort|schon) )*aufgefallen)", re.IGNORECASE)
_UNSURE = re.compile(
    r"\b(?:ob|vielleicht|unsicher|wenn|hoff\w*|fürcht\w*|befürcht\w*|glaub\w*|denk\w*|vermut\w*|wahrscheinlich|möglich\w*|"
    r"schätz\w*|ahnung|weiß|frag\w*|hätte\w*|könnte\w*|würde\w*|wäre\w*|angst|eventuell|anscheinend|angeblich|meine ich|ich meine)\b", re.IGNORECASE)


def _states_noticed(answer: str) -> bool:
    """Every clause is about the restlessness, and somebody else noticed it for certain."""
    if "?" in answer or _UNSURE.search(answer):
        return False
    clauses = [" ".join(re.sub(r"^\W*ja\b", " ", part, flags=re.IGNORECASE).split())
               for part in _CLAUSE_BORDER.split(_FREQUENCY.sub(" ", answer))]
    noticed = [bool(_NOTICED.fullmatch(clause)) for clause in clauses]
    return any(noticed) and all(hit or _only_about_the_symptom(clause, "MOTOR") for hit, clause in zip(noticed, clauses))


_GUILT = r"(?:mitschuldig|schuldig\w*|schuldgefühle?n?|schuld|gewissensbisse|(?:selbst)?vorwürfe|schlechtes gewissen)"
_GUILT_REASON = re.compile(rf"\b{_GUILT}\b(?P<between>[^.!?;]*?)\b(?P<word>weil|wegen|da ich|denn ich)\b(?P<reason>[^.!?;]*)", re.IGNORECASE)
# A reason names something: "wegen der Trennung", "an der Trennung schuld". Not "wegen allem Möglichen",
# "wegen der ganzen Sache" or "wegen irgendwas".
_VAGUE = (r"(?:sachen?|dinge?n?|ding|ganzen?|ganzes|kleinigkeit(?:en)?|mist|kram|zeug|situation|umstände[n]?|grund|gründe[n]?|alles|allem|"
          r"meiste[n]?|zustand|lage|geschichte[n]?|thema|themen)")
_OF = r"(?:der|des|dem|den|die|meine[rsmn]?|unsere[rsmn]?)"
_NAMED_AFTER = re.compile(
    rf"\bwegen {_OF} (?!{_VAGUE}\b)\w+(?=\s*(?:$|,|\b(?:von|mit|vor|und|habe|hatte|gefühlt|schuldig|gemacht|gehabt)\b))", re.IGNORECASE)
_GUILTY_OF = re.compile(
    rf"\bich (?:bin |war )?(?:an {_OF} (?!{_VAGUE}\b)\w+ schuld|schuld an {_OF} (?!{_VAGUE}\b)\w+\s*$)", re.IGNORECASE)
_NO_REASON = frozenset({"alles", "allem", "nichts", "mal", "man", "viel", "gab", "irgendwie", "blöd", "doof",
                        "immer", "nun", "normal", "jedes", "halt", "einmal", "bleibt", "nicht", "anders", "wie", "mein", "meine", "im", "am", "kein"})


def _names_guilt_reason(sentence: str) -> bool:
    """The reason must follow the guilt directly: "schuldig, weil …", not "schuldig und schlief nicht, weil …"."""
    if re.search(r"\b(?:ob|ahnung|weiß|wusste|vielleicht|nicht (?:wirklich )?schuld)\b", sentence, re.IGNORECASE):
        return False
    if _GUILTY_OF.search(sentence) or re.search(rf"\b(?:grundlos|ohne grund) {_GUILT}\b", sentence, re.IGNORECASE):
        return True
    found = _GUILT_REASON.search(sentence)
    if not found:
        return False
    between = set(re.findall(r"\w+", _FREQUENCY.sub(" ", found["between"].casefold())))
    if (not between <= _PLAIN_WORDS | {"gemacht", "gehabt"} - {"und", "konnte"}
            or re.search(r"schuld(?!ig\s*$)|gefühle|gewissen|\bdaran\b|\bwas\b|welche", found["reason"], re.IGNORECASE)):
        return False
    if found["word"].casefold() == "wegen":
        return bool(_NAMED_AFTER.search(sentence))
    # "weil ich ausgefallen bin" says something, "weil ich nicht anders kann" does not.
    return bool({word.casefold() for word in re.findall(r"\w+", found["reason"])} - _PLAIN_WORDS - _NO_REASON)


def _states_guilt_reason(answer: str) -> bool:
    if "?" in answer or re.search(r"\b(?:erinner\w*|ahnung|irgend\w*|weiß)\b", answer, re.IGNORECASE):
        return False
    return any(_names_guilt_reason(sentence) for sentence in re.split(r"[.!;]+", answer))


_PROTECTION = re.compile(
    r"\b(?:zu (?:meinem|meinem eigenen|ihrem|unserem) schutz|zu (?:meiner|meiner eigenen|deren) sicherheit|"
    r"wegen (?:selbst|fremd|eigen)gefährdung|um (?:mich|andere|mich selbst)(?: (?:und|oder) (?:andere|mich))? zu schützen|"
    r"damit ich (?:mir|mich|andere[n]?|niemande[nm])(?: selbst)?(?: oder andere[n]?)? (?:nichts antue|nicht (?:gefährde|verletze)|gefährde|verletze))\b", re.IGNORECASE)
# Words that may stand beside "zu meinem Schutz": the stay itself, nothing else that was done for protection.
_STAY = frozenset("krankenhaus klinik psychiatrie station eingewiesen eingeliefert aufgenommen behandelt wurde worden musste ins im "
                  "einer eine die den dem ein einen zwei drei vier tage tagen woche wochen monat monate lang stationär und".split())


def _states_protection(answer: str) -> bool:
    rest = set(re.findall(r"\w+", _PROTECTION.sub(" ", answer.casefold())))
    return "?" not in answer and bool(_PROTECTION.search(answer)) and rest <= _PLAIN_WORDS | _STAY


# suspected_cause is always asked: whether a doctor sees a medicine or an illness as the trigger
# cannot be read safely from a free reply ("Die Depression lag an der Trennung").
DETAIL_KINDS = frozenset({"daily", "observable", "guilt_reason", "harm_prevention", "suspected_cause"})


def _applies(detail: dict, said: str) -> bool:
    """
    The printed "Weshalb ... schuldig" belongs to every yes, also to "Ja." and "Ja, beides.".

    Only a reply that names worthlessness and no guilt, or denies guilt, leaves it out.
    """
    if detail["kind"] != "guilt_reason":
        return True
    if not re.search(rf"\b(?:wertlos\w*|nutzlos\w*|{_GUILT})\b", said, re.IGNORECASE):
        return True
    if re.search(r"\b(?:beide[ns]?|vorgeworfen|vorwerfe|werfe mir|warf mir)\b", said, re.IGNORECASE):
        return True
    # "Ich fühlte mich schuldig, obwohl ich nicht schuld war" still reports guilt.
    said = re.sub(rf"\b(?:nicht|keine?|nie)\s+(?:(?:wirklich|direkt|richtig)\s+)?{_GUILT}\b", " ", said, flags=re.IGNORECASE)
    return bool(re.search(rf"\b{_GUILT}\b", said, re.IGNORECASE))


def _mentions(kind: str, answers: list[str], item_id: str) -> bool:
    if kind == "daily":
        return any(_states_frequency(answer, item_id) for answer in answers)
    if kind == "observable":
        return any(_states_noticed(answer) for answer in answers)
    if kind == "guilt_reason":
        return any(_states_guilt_reason(answer) for answer in answers)
    return kind == "harm_prevention" and any(_states_protection(answer) for answer in answers)


def _heard(detail: dict, details, turns: list[dict], no_answer, about) -> list[str]:
    """The replies that can state this detail."""
    # "Weil ich immer alles falsch mache" answers the reason, not how often it happened.
    other = {entry["question"] for entry in details if entry["kind"] != detail["kind"]}
    return [turn["answer"] for number, turn in enumerate(turns)
            if number not in no_answer and turn["prompt"] not in other
            and (about or {}).get(number, detail["kind"]) == detail["kind"]]


def detail_stated(detail: dict, turns: list[dict], *, details=(), item_id="", no_answer=frozenset(), about=None) -> bool:
    """True if the participant's words really contain this detail."""
    return _mentions(detail["kind"], _heard(detail, details, turns, no_answer, about), item_id)


def open_details(item: dict, turns: list[dict], *, no_answer=frozenset(), about=None) -> list[dict]:
    """
    Required details neither mentioned nor asked yet. Each is asked at most once, so this cannot loop.

    no_answer holds the positions of questions back and side remarks: "Was meinen Sie mit fast
    jeden Tag?" states no frequency. about maps the position of a reply to the detail it was about.
    """
    said = " ".join(turn["answer"] for number, turn in enumerate(turns) if number not in no_answer)
    asked = {turn["prompt"] for turn in turns}
    details = item.get("required_details") or []

    return [detail for detail in details
            if detail["question"] not in asked and _applies(detail, said) and not _mentions(
                detail["kind"], _heard(detail, details, turns, no_answer, about), item["id"])]
