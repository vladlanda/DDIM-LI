# Case-study events: source ledger

Reported events used for the case-study figure (`case_events.csv`, `select_case_studies.py --events`).
News items have no DOIs, so the WRITING_RULES.md DOI check is replaced here by: open the URL,
confirm date, place, casualties and damage against the article text, record discrepancies.
Checked 2026-11-30. BibTeX keys refer to `references_events.bib`. Local times are converted to UTC
(Rwanda, eastern DRC: UTC+2; Uganda, Kenya: UTC+3; Nigeria: UTC+1).

Rule for the paper: these sources go in the Supplementary Information (Supplementary Table 2 and its
reference list); the main text cites the table. Report impacts exactly as the source states them;
"damage" is written only where the article reports it (several state none, or are silent).

| event | what the source states | damage | keys | status / notes |
|---|---|---|---|---|
| Ngoma, Rwanda, 4 Jan 2026 | ~17:30 local (15:30 UTC); farmers sheltering in a port-guard house, Jarama Sector, near the Akagera wetland and the Burundi border; 9 killed (incl. 3 women), 6 injured | Governor: "no damage to infrastructure or property reported" | nyandwi2026ngoma, igihe2026ngoma | VERIFIED (New Times page opened; IGIHE via ACLENet copy) |
| Oyam, Uganda, 17 Feb 2026 | classroom struck during "the 4 pm drizzles" (13:00 UTC), Kamdini sub-county; 1 teacher killed; pupils injured | none reported | apunyo2026oyam, monitor2026oyam | VERIFIED from two outlets, but they DISAGREE: New Vision (police) 16 pupils injured, teacher named Jimmy Otim; Daily Monitor 18 pupils, teacher named Joseph Ebwanga. Write "16-18 pupils injured" or cite the police figure (16) |
| Ngoma, Rwanda, 13 Apr 2026 | Gashanda Sector, Ngoma District; 1 killed, 26 injured; time not stated | not stated | nkangura2026ngoma | VERIFIED (summary and photo caption; full body truncated). NOT USED: no time reported, and the whole-day search found only a few MTG-LI flashes within 30 km (best t0 08:30 UTC, ensemble AP 0.21) -- the reported strike cannot be identified in the LI data (isolated cell below LI detection, wrong date/place, or a detection miss) |
| Kabale, Uganda, 3 May 2026 | ~17:00 local (14:00 UTC; another outlet says 17:30); 3 children killed sheltering in a home kitchen during a heavy downpour, Kahama village, Buhara sub-county; no injuries reported | struck structure (kitchen) only | nantaba2026kabale | VERIFIED (Nile Post page opened) |
| Rwanda, same day, 3 May 2026 | 7 killed in Burera (2), Rutsiro and Rubavu (5), per the emergency-management ministry (MINEMA) | not stated | havugarurema2026rwanda | VERIFIED via ACLENet copy (IntoRwanda); supports describing 3 May as a regional outbreak |
| Ganye, Nigeria, 19 Jul 2026 | heavy downpour; 6 children killed instantly, 4 injured while harvesting groundnuts, Dadiri-Tirgali village, Garum District, Ganye LGA, Adamawa State; time not stated | none reported | dankano2026ganye | VERIFIED (Daily Trust page opened). Police confirmation also reported (The Gazette, 20 Jul 2026) |
| Maracha, Uganda, 1 Aug 2026 | 6 members of one family killed (named), Oleba Town Council; "heavy downpour on Saturday morning" (search snippet of the same article) | not stated | monitor2026maracha | VERIFIED (page opened; author and time not shown on the page) |
| Irumu (Tchabi), DR Congo, 2 Feb 2026 | 16 pupils (11 girls, 5 boys) seriously injured at a primary school, Tchabi, >100 km south of Bunia; >50 pupils struck at the same place the previous year | school activities disrupted; no physical damage reported | okapi2026tchabi | VERIFIED (AllAfrica/Radio Okapi page opened). Coordinates uncertain: 40 km search radius |
| Rutshuru, DR Congo, 19 Feb 2026 | afternoon, heavy rain; 2 killed (a man in his fifties, Kako; a 10-year-old boy, Rubare), the boy's mother seriously injured; Kisigari | not stated | prunelle2026rutshuru | VERIFIED via ACLENet copy |
| Mambasa, DR Congo, 11 May 2026 | morning, heavy rain; 7 struck (6 pupils, 1 teacher), 1 pupil killed; EP 2 Tobola, 18 km along the Kisangani road | not stated | lebisabo2026mambasa | VERIFIED via ACLENet copy |
| Lake Victoria (Usigu), Kenya, 28 Dec 2025 | Sunday evening; boat with 7 fishermen overturned when "strong winds struck"; 5 drowned (2 bodies recovered at the time), 1 rescued | — | juma2025usigu | VERIFIED. Article does NOT mention a storm, rain or lightning: present only as a convective-windstorm case if MTG-LI shows lightning nearby |
| Lake Victoria (Mayuge), Uganda, 17 Mar 2026 | evening; overloaded boat (14 aboard, farm produce) sank "amid strong winds", Bugoto landing site; 6 dead, 8 rescued | — | monitor2026mayuge | VERIFIED. Overloading is the stated main cause; weakest case, use only with LI support |

Not used (no reliable date/time, or outside the regions/test period): Moulvoudaye (Cameroon, May 2026,
date not given), Moula (Chad, 4 May 2026, location not pinned), Kisoro/Bushenyi/Buyende (Uganda;
smaller events, kept as reserves), Palabek church strike (Nov 2024, before the test period).

Context sources (may be cited in the Introduction, after the usual ledger check): ACLENet maintains
the largest public database of lightning casualties in Africa (over 2,100 entries as of June 2026;
allAfrica / The Conversation, 11 Aug 2026); Rwanda: lightning caused ~45% of disaster deaths in
2023-2024 (NISR Statistical Yearbook 2025, as reported by The New Times, 12 Jan 2026) -- cite the
yearbook itself, not the newspaper, after locating it.
