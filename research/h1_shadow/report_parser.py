"""Frozen subset of the production official NBA PDF parser (2026-12-27)."""
import re,unicodedata
from datetime import datetime,timezone
from zoneinfo import ZoneInfo
ET=ZoneInfo('America/New_York')
ALIASES={'NYK':'NY','GSW':'GS','SAS':'SA','NOP':'NO','UTA':'UTAH','BKN':'BKN','BRK':'BKN','PHO':'PHX','WAS':'WSH'}
STATUS=re.compile(r'^(Out|Doubtful|Questionable|Probable|Available|NOT YET SUBMITTED|No Injuries to Report)$',re.I)
def code(s):return ALIASES.get(s,s)
def norm(s):return ''.join(c for c in unicodedata.normalize('NFKD',s.casefold()) if c.isalnum() and not unicodedata.combining(c))
def parse_official(text,report_time,team_names):
    # PDF layout column offsets vary by page. Split visually separated columns, carry team/matchup across pages.
    header=re.search(r'Injury Report:\s*(\d{2}/\d{2}/\d{2}\s+\d{2}:\d{2}\s+[AP]M)',text)
    if not header:raise ValueError('missing report header')
    published=datetime.strptime(header.group(1),'%m/%d/%y %I:%M %p').replace(tzinfo=ET).astimezone(timezone.utc)
    if published!=report_time:raise ValueError('report timestamp mismatch')
    day=None;match=None;team=None;sections={};unparsed=0
    for line in text.splitlines():
        bits=re.split(r'\s{2,}',line.strip())
        if not bits or not bits[0]:continue
        if re.fullmatch(r'\d{2}/\d{2}/\d{4}',bits[0]):
            day=datetime.strptime(bits[0],'%m/%d/%Y').date().isoformat();match=None;team=None
        for bit in bits:
            if re.fullmatch(r'[A-Z]{2,3}@[A-Z]{2,3}',bit):
                match=' @ '.join(code(x) for x in bit.split('@'));team=None
            if bit in team_names:
                team=team_names[bit]
                if day and match:sections.setdefault((day,match,team),{'submission':'unknown','rows':[]})
        if not day or not match or not team:continue
        idx=next((i for i,x in enumerate(bits) if STATUS.fullmatch(x)),None)
        if idx is None:continue
        section=sections[(day,match,team)];st=bits[idx]
        if st.upper()=='NOT YET SUBMITTED':section['submission']='not_submitted';continue
        if st.lower()=='no injuries to report':section['submission']='submitted';continue
        if idx==0 or ',' not in bits[idx-1]:unparsed+=1;continue
        last,first=bits[idx-1].split(',',1)
        section['submission']='submitted';section['rows'].append({'name':first.strip()+' '+last.strip(),'status':st,'source_name':bits[idx-1]})
    if not sections or unparsed:raise ValueError(f'PDF schema incomplete: {len(sections)} sections, {unparsed} unparsed status rows')
    return sections
