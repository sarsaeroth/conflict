# Coding task

Each line of a batch file is one JSON item: a published report about computer intrusions and one hacking group it mentions.
`opening` is the start of the report; `sentences` are the sentences most likely to say where the group comes from (some are noise).
`[PUBLISHER]` hides company names. Code ONLY from the text given. Do not use what you know about the group or who might have written it.
If the text does not say where the group comes from, the answer is "none", even if you know.

For every item write one JSON line: {"id":.., "about":.., "origin":.., "country":.., "year":.., "quote":..}

about   "main"    the group (or a campaign the report ties to it) is a main subject of the report
        "mention" it is only mentioned in passing, e.g. for comparison, or as one of many
origin  what the report says about where THE FOCAL GROUP comes from or who it works for. Take the strongest that applies:
        "state"    the report, in its own voice, ties it to a named government or its services ("sponsored by the X government",
                   "X state-sponsored", "works for X's military intelligence"), also with "likely", "we assess", "believed to be"
        "place"    in its own voice, names the country but not a government ("X-based", "X hackers", "X threat group", "X APT", "originates from X", "X nexus")
        "others"   names a country only by reporting what others say ("reportedly", "others have attributed", "according to the US government")
        "hint"     no country named as origin, but a clue is offered as a clue: language of the hackers or code ("X-speaking"), working hours or time
                   zone, "nation-state actor" with no nation, targets said to match some state's interests
        "none"     nothing. Naming the VICTIMS' countries alone is "none". A malware's interface language with no inference drawn is "none".
country the country named or hinted as ORIGIN, in English; "" if none
year    the latest year in which the report describes the hackers as active, as a number; null if the text gives no year of activity
        (a publication date alone counts only if the text presents the activity as current at that time)
quote   the words, at most 25, that decided "origin"; "" for none

Read every item yourself; do not write a script to guess codes.
