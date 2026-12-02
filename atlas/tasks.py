"""Task battery v2 (legacy, frozen) and v3 (2026-11-08): minimal-pair prompts with a two-token readout (pos minus neg logit).

Each example: dict(task, cat, block, text, pos, neg, cls). `cls` = the correct answer's class
(e.g. 'sg'/'pl', 'female'/'male', 'yes'/'no') for class-conditional analyses. Blocks group
lexical items; FIT/TEST split by a stable hash of (task, block).

Versions
- v2 (`generate()`, `split()`): byte-identical to all atlases run before 2026-11-08 (29 atlases + stream_atlas). Kept for
  reproduction: `build(version=2)` is the LIBRARY DEFAULT because many tools rebuild the old TEST sets from it
  (newmodel_followup, error_scanner_verify, paper_skaner, ...). sha256 of json.dumps(generate(), sort_keys=True) =
  52138ffa9e8952633df06aa3bce31782af218a44a01eaac8d52195f40e3f27ef (10295 rows).
- v3 (`generate_v3()`, `split_v3()`): the run scripts (atlas.pipeline, atlas.stream_atlas) default to it and record
  `battery_version` in their outputs. Fixes from FAZA 0 / audits F W10, G §4.1: every task gets >= V3_MIN_TEST_BLOCKS
  (10) TEST lexical blocks where the inventory allows (larger entity lists, disjoint from paper_gen/data/paper_L,
  stream_atlas N2/P2, confirm_strict and blank_test.CAP), TEST blocks are chosen by a deterministic hash order
  STRATIFIED by class so both classes keep >= V3_MIN_CLASS_SHARE (30%) of TEST rows; gender_analogy gets both
  directions (female/male), copy_seq two target positions (p3/p2) so neither is single-class any more; emotion 20
  events (10/10), numbers 20 number words. days (7 items), months (12), addition (8) cannot reach 10 lexical blocks —
  flagged MAX_BLOCKS_LT_10 in `battery_info(3)`; greater_than stays single-class (SINGLE_CLASS_DESIGN).
  `v2_blocks(task)` lists the legacy blocks so a v3 row with block not in it is lexically NEW w.r.t. every old atlas.
"""
import hashlib,itertools,random,math

NOUNS=[('gardener','gardeners'),('librarian','librarians'),('teacher','teachers'),('doctor','doctors'),('farmer','farmers'),
 ('pilot','pilots'),('singer','singers'),('painter','painters'),('baker','bakers'),('student','students'),('lawyer','lawyers'),
 ('driver','drivers'),('writer','writers'),('nurse','nurses'),('worker','workers'),('player','players'),('author','authors'),
 ('officer','officers'),('soldier','soldiers'),('manager','managers'),('dancer','dancers'),('visitor','visitors'),
 ('engineer','engineers'),('cook','cooks'),('guard','guards'),('clerk','clerks'),('banker','bankers'),('tourist','tourists'),
 ('neighbor','neighbors'),('friend','friends'),('child','children'),('woman','women'),('man','men'),('boy','boys'),('girl','girls')]
PLACES=[('orchard','orchards'),('archive','archives'),('table','tables'),('window','windows'),('building','buildings'),('bridge','bridges'),
 ('station','stations'),('garden','gardens'),('tower','towers'),('house','houses'),('lake','lakes'),('road','roads'),('car','cars'),('tree','trees')]
OBJ_PL=[('cat','cats'),('dog','dogs'),('book','books'),('apple','apples'),('chair','chairs'),('bird','birds'),('car','cars'),('pen','pens'),('cup','cups'),('key','keys'),('box','boxes'),('flower','flowers')]
MALE=['John','David','Michael','James','Robert','Daniel','Thomas','Mark','Paul','Peter','George','Kevin','Brian','Steven','Eric','Jason','Ryan','Adam','Frank','Henry','Tom','Jack','Harry','Sam','Luke','Alex','Ben','Max']
FEMALE=['Mary','Sarah','Emma','Anna','Laura','Lisa','Julia','Rachel','Emily','Jessica','Susan','Linda','Karen','Nancy','Helen','Amy','Alice','Kate','Grace','Sophie','Lucy','Jane','Ruth','Rose','Eva','Mia','Ella','Zoe']
GENDER_NOUNS=[('king','queen'),('man','woman'),('boy','girl'),('father','mother'),('brother','sister'),('son','daughter'),('husband','wife'),('uncle','aunt'),('prince','princess'),('actor','actress'),('waiter','waitress'),('nephew','niece'),('grandfather','grandmother'),('gentleman','lady'),('monk','nun')]
PAIRS=[('full','empty'),('open','closed'),('on','off'),('hot','cold'),('wet','dry'),('clean','dirty'),('locked','unlocked'),('broken','fixed'),('light','heavy'),('loud','quiet'),('new','old'),('safe','dangerous')]
OBJ=['bottle','gate','switch','cup','door','box','room','lamp','bag','road','car','window','radio','floor','bucket','house','phone','oven']
CAPITALS=[('France','Paris'),('Germany','Berlin'),('Italy','Rome'),('Spain','Madrid'),('Japan','Tokyo'),('England','London'),('Russia','Moscow'),
 ('Egypt','Cairo'),('Peru','Lima'),('Norway','Oslo'),('Greece','Athens'),('Austria','Vienna'),('Poland','Warsaw'),('Ireland','Dublin'),
 ('Portugal','Lisbon'),('Sweden','Stockholm'),('China','Beijing'),('Kenya','Nairobi'),('Cuba','Havana'),('Canada','Ottawa'),('Thailand','Bangkok'),('Chile','Santiago'),('Turkey','Ankara'),('Iran','Tehran')]
LANG=[('France','French'),('Germany','German'),('Italy','Italian'),('Spain','Spanish'),('Japan','Japanese'),('Russia','Russian'),('China','Chinese'),('Poland','Polish'),('Greece','Greek'),('Sweden','Swedish'),('Portugal','Portuguese'),('Turkey','Turkish'),('Korea','Korean'),('Netherlands','Dutch')]
ANT=[('hot','cold'),('big','small'),('fast','slow'),('up','down'),('happy','sad'),('good','bad'),('old','young'),('high','low'),('rich','poor'),('hard','soft'),('dark','light'),('long','short'),('strong','weak'),('early','late'),('wet','dry'),('loud','quiet'),('open','closed'),('full','empty'),('heavy','light'),('thick','thin')]
COLORS=[('sky','blue'),('grass','green'),('snow','white'),('coal','black'),('blood','red'),('banana','yellow'),('orange','orange'),('night','dark'),('leaf','green'),('sun','yellow'),('milk','white'),('cherry','red'),('ocean','blue'),('chocolate','brown')]
SOUNDS=[('dog','bark'),('cat','meow'),('cow','moo'),('lion','roar'),('duck','quack'),('sheep','baa'),('owl','hoot'),('snake','hiss'),('horse','neigh'),('bee','buzz')]
DAYS=['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
MONTHS=['January','February','March','April','May','June','July','August','September','October','November','December']
NUMS=['one','two','three','four','five','six','seven','eight','nine','ten','eleven','twelve']
LETTERS=list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
POS_ADJ=['wonderful','excellent','amazing','great','delightful','fantastic','brilliant','lovely']
NEG_ADJ=['terrible','awful','horrible','dreadful','boring','disappointing','poor','bad']
THINGS=['movie','book','meal','hotel','concert','game','show','trip','class','product']
EMO=[('won the lottery','happy','sad'),('lost her keys','sad','happy'),('got a promotion','happy','sad'),('missed the train','sad','happy'),('passed the exam','happy','sad'),('broke his leg','sad','happy'),('found a puppy','happy','sad'),('lost the game','sad','happy')]
VERBS=[('walk','walked'),('play','played'),('jump','jumped'),('cook','cooked'),('clean','cleaned'),('paint','painted'),('watch','watched'),('call','called'),('open','opened'),('visit','visited')]
AN=[('apple','an'),('orange','an'),('egg','an'),('umbrella','an'),('hour','an'),('idea','an'),('elephant','an'),('owl','an'),('banana','a'),('car','a'),('dog','a'),('house','a'),('book','a'),('table','a'),('cat','a'),('tree','a')]

def _ex(task,cat,block,text,pos,neg,cls):return dict(task=task,cat=cat,block=block,text=text,pos=pos,neg=neg,cls=cls)

def generate():
    o=[];E=_ex
    # --- syntax: number agreement
    for (s,p),(a,ap) in itertools.product(NOUNS,PLACES):
        o+=[E('sva_probably','syntax',s,f'The {s} beside the {ap} probably',' is',' are','sg'),E('sva_probably','syntax',s,f'The {p} beside the {a} probably',' are',' is','pl')]
        o+=[E('sva_was','syntax',s,f'Yesterday the {s} near the {ap}',' was',' were','sg'),E('sva_was','syntax',s,f'Yesterday the {p} near the {a}',' were',' was','pl')]
        o+=[E('sva_has','syntax',s,f'The {s} next to the {ap}',' has',' have','sg'),E('sva_has','syntax',s,f'The {p} next to the {a}',' have',' has','pl')]
        o+=[E('sva_simple','syntax',s,f'The {s}',' is',' are','sg'),E('sva_simple','syntax',s,f'The {p}',' are',' is','pl')] if a=='orchard' else []
    for (s,p),(a,ap) in itertools.product(NOUNS,NOUNS):
        if s!=a:o+=[E('sva_that','syntax',s,f'The {s} that the {ap} can see',' is',' are','sg'),E('sva_that','syntax',s,f'The {p} that the {a} can see',' are',' is','pl')]
    for (s,p),n in itertools.product(OBJ_PL,NUMS[1:8]):
        o+=[E('plural_after_num','syntax',s,f'I saw one big',' '+s,' '+p,'sg'),E('plural_after_num','syntax',s,f'I saw {n} big',' '+p,' '+s,'pl')]
    for (w,art),fr in itertools.product(AN,['I ate','She found','We saw','He wanted','They bought','You need']):
        o.append(E('article_a_an','syntax',w,f'{fr} {art} {w}. It was',' '+art,' '+('a' if art=='an' else 'an'),art)) if False else None
    for (v,pst),n in itertools.product(VERBS,MALE[:10]+FEMALE[:10]):
        o+=[E('tense','syntax',v,f'Yesterday {n}',' '+pst,' '+v+'s','past'),E('tense','syntax',v,f'Every day {n}',' '+v+'s',' '+pst,'present')]
    # --- gender
    for n in MALE:
        o+=[E('pronoun_so','gender',n,f'{n} was tired after the long trip, so',' he',' she','male'),E('pronoun_his','gender',n,f'{n} could not find',' his',' her','male'),
            E('pronoun_said','gender',n,f'{n} said that',' he',' she','male'),E('reflexive','gender',n,f'{n} looked at',' himself',' herself','male')]
    for n in FEMALE:
        o+=[E('pronoun_so','gender',n,f'{n} was tired after the long trip, so',' she',' he','female'),E('pronoun_his','gender',n,f'{n} could not find',' her',' his','female'),
            E('pronoun_said','gender',n,f'{n} said that',' she',' he','female'),E('reflexive','gender',n,f'{n} looked at',' herself',' himself','female')]
    for (m,f),fr in itertools.product(GENDER_NOUNS,['The','My','Her','His','That','Our']):
        o+=[E('gender_noun_pronoun','gender',m,f'{fr} {m} said that',' he',' she','male'),E('gender_noun_pronoun','gender',f,f'{fr} {f} said that',' she',' he','female')]
    for (m,f),(m2,f2) in itertools.product(GENDER_NOUNS,GENDER_NOUNS):
        if m!=m2:o+=[E('gender_analogy','gender',m,f'{m2} is to {f2} as {m} is to',' '+f,' '+m,'female')]
    # --- logic / negation
    for o_,(x,y) in itertools.product(OBJ,PAIRS):
        o+=[E('yesno','logic',o_,f'Statement: The {o_} is {x}.\nQuestion: Is the {o_} {x}?\nAnswer:',' Yes',' No','yes'),
            E('yesno','logic',o_,f'Statement: The {o_} is not {x}.\nQuestion: Is the {o_} {x}?\nAnswer:',' No',' Yes','no'),
            E('yesno','logic',o_,f'Statement: The {o_} is {x}.\nQuestion: Is the {o_} {y}?\nAnswer:',' No',' Yes','no'),
            E('truefalse','logic',o_,f'The {o_} is {x}. True or false: the {o_} is {x}. Answer:',' True',' False','true'),
            E('truefalse','logic',o_,f'The {o_} is {x}. True or false: the {o_} is {y}. Answer:',' False',' True','false')]
    # --- facts
    for (c,cap),(c2,cap2) in itertools.product(CAPITALS,CAPITALS):
        if c!=c2:o.append(E('capital','facts',c,f'The capital of {c} is',' '+cap,' '+cap2,cap))
    for (c,l),(c2,l2) in itertools.product(LANG,LANG):
        if c!=c2:o.append(E('language','facts',c,f'People in {c} speak',' '+l,' '+l2,l))
    for (t,col),(t2,col2) in itertools.product(COLORS,COLORS):
        if col!=col2:o.append(E('color','facts',t,f'The color of the {t} is',' '+col,' '+col2,col))
    for (a,s),(a2,s2) in itertools.product(SOUNDS,SOUNDS):
        if a!=a2:o.append(E('animal_sound','facts',a,f'The {a} goes',' '+s,' '+s2,s))
    # --- lexical semantics
    for (x,y),(x2,y2) in itertools.product(ANT,ANT):
        if x!=x2 and y!=y2:o.append(E('antonym','lexical',x,f'The opposite of {x} is',' '+y,' '+y2,y))
    for thing,(pa,na) in itertools.product(THINGS,zip(POS_ADJ,NEG_ADJ)):
        o+=[E('sentiment','lexical',thing,f'The {thing} was {pa}. Overall, my experience was',' good',' bad','pos'),
            E('sentiment','lexical',thing,f'The {thing} was {na}. Overall, my experience was',' bad',' good','neg')]
    for (ev,good,bad),n in itertools.product(EMO,MALE[:12]+FEMALE[:12]):
        o.append(E('emotion','lexical',ev,f'{n} {ev}, so {n} felt',' '+good,' '+bad,good))
    # --- sequences
    for i in range(7):
        a,b,c,d=DAYS[i],DAYS[(i+1)%7],DAYS[(i+2)%7],DAYS[(i+3)%7]
        for st in ['Today is','The meeting moved from','Every week:','Schedule:','We met on','Open on']:
            o.append(E('days','sequence',a,f'{st} {a}, {b},',' '+c,' '+d,c))
    for i in range(12):
        a,b,c,d=MONTHS[i],MONTHS[(i+1)%12],MONTHS[(i+2)%12],MONTHS[(i+3)%12]
        for st in ['Months:','The calendar shows','Season:','From']:
            o.append(E('months','sequence',a,f'{st} {a}, {b},',' '+c,' '+d,c))
    for i in range(9):
        a,b,c,d=NUMS[i],NUMS[i+1],NUMS[i+2],NUMS[i+3]
        for st in ['Count:','Numbers:','She counted','We said','He wrote']:
            o.append(E('numbers','sequence',a,f'{st} {a}, {b},',' '+c,' '+d,c))
    for i in range(22):
        a,b,c,d=LETTERS[i:i+4]
        for st in ['Letters:','Alphabet:','He typed','Sequence:']:
            o.append(E('letters','sequence',a,f'{st} {a} {b}',' '+c,' '+d,c))
    for a,b in itertools.product(range(1,9),range(1,9)):
        if a+b<10:o.append(E('addition','sequence',str(a),f'{a} + {b} =',' '+str(a+b),' '+str(a+b+1),str(a+b)))
    for y in range(1710,1990,7):
        yy=y%100
        if 2<yy<97:o.append(E('greater_than','sequence',str(y//10),f'The war lasted from the year {y} to the year {y//100}',str(yy+1).zfill(2),str(yy-1).zfill(2),'gt'))
    # --- reasoning / copying
    for a,b in itertools.permutations(MALE[:10]+FEMALE[:10],2):
        o.append(E('ioi','reasoning',a,f'When {a} and {b} went to the store, {b} gave a drink to',' '+a,' '+b,a))
    for a,b in itertools.permutations(MALE[10:20],2):
        o.append(E('induction','reasoning',a,f'{a} {b} met at noon. Later, {a}',' '+b,' '+a,b)) if False else None
    rng=random.Random(5)
    for k in range(240):
        w=rng.sample(['red','blue','cat','tree','moon','fish','door','star','book','rain','song','gold','salt','wind','fire','lamp'],5)
        o.append(E('copy_seq','reasoning',w[0],f'{w[0]} {w[1]} {w[2]} {w[3]} {w[4]} {w[0]} {w[1]} {w[2]}',' '+w[3],' '+w[4],'copy'))
    return o

def split(block,task,test_frac=0.3):
    h=int(hashlib.sha256(f'{task}|{block}'.encode()).hexdigest(),16)%1000
    return 'TEST' if h<test_frac*1000 else 'FIT'

# ============================================================ v3 (2026-11-08) ============================================================
DEFAULT_VERSION=2            # library default = legacy (reproduction tools rebuild old TEST sets); run scripts pass version=3
V3_MIN_TEST_BLOCKS=10;V3_MIN_FIT_BLOCKS=4;V3_TEST_FRAC=0.3;V3_MIN_CLASS_SHARE=0.3;V3_MIN_FIT_ROWS=20   # 20 = atlas.pipeline task threshold
# --- v3 extension lists: DISJOINT from the v2 lists above, from atlas/paper_gen.py (data/paper_L), stream_atlas N2/P2, confirm_strict lists
#     and blank_test.CAP (checked by check_v3_disjoint()).
NOUNS_V3=[('editor','editors'),('miner','miners'),('hunter','hunters'),('potter','potters'),('coach','coaches'),('bishop','bishops'),('knight','knights'),
 ('merchant','merchants'),('scholar','scholars'),('broker','brokers'),('trainer','trainers'),('cyclist','cyclists'),('swimmer','swimmers'),('runner','runners'),
 ('climber','climbers'),('boxer','boxers'),('diver','divers'),('hiker','hikers'),('inspector','inspectors'),('professor','professors'),('reporter','reporters'),
 ('designer','designers'),('composer','composers'),('juror','jurors')]
PLACES_V3=[('cottage','cottages'),('castle','castles'),('meadow','meadows'),('valley','valleys'),('island','islands'),('market','markets'),('temple','temples'),
 ('palace','palaces'),('stadium','stadiums'),('village','villages'),('forest','forests'),('desert','deserts'),('wall','walls'),('pond','ponds'),('cliff','cliffs'),('farm','farms')]
OBJ_PL_V3=[('shoe','shoes'),('ball','balls'),('coin','coins'),('stone','stones'),('egg','eggs'),('plant','plants'),('shell','shells'),('nut','nuts'),('card','cards'),('toy','toys'),('ship','ships'),('bike','bikes')]
MALE_V3=['Gerald','Howard','Keith','Lawrence','Nicholas','Ralph','Russell','Scott','Timothy','Wayne','Albert','Bruce','Craig','Derek','Douglas','Eugene','Harold','Jerry','Leonard','Marcus','Carl','Dennis','Gary','Larry','Roger','Vincent','Warren','Gordon']
FEMALE_V3=['Barbara','Carol','Deborah','Donna','Dorothy','Janet','Joyce','Judy','Kathleen','Martha','Michelle','Pamela','Patricia','Sandra','Sharon','Shirley','Teresa','Brenda','Cynthia','Gloria','Heather','Beverly','Denise','Marilyn','Paula','Rita','Valerie','Wanda']
GENDER_NOUNS_V3=[('stag','doe'),('groom','bride'),('spokesman','spokeswoman'),('cock','hen'),('daddy','mommy'),('guy','gal'),('male','female')]   # 08.11 evening: single-token in Qwen2.5/Qwen3/gemma-2/gemma-3/Llama-3.2
GENDER_PL_V3=[('kings','queens'),('brothers','sisters'),('fathers','mothers'),('sons','daughters'),('husbands','wives'),('boys','girls'),('men','women'),('gentlemen','ladies')]   # gender_analogy only (plural pronoun mismatch)
OBJ_V3=['hammer','pencil','glove','sofa','carpet','towel','fridge','saucer','ticket','napkin','spoon','fork','knife','plate','bowl','jacket','scarf','boot','belt','hat','coat','shirt','ring','clock','bell','drum','guitar','piano','brush','comb','soap','sponge']
CAPITALS_V3=[('India','Delhi'),('America','Washington'),('New Zealand','Wellington'),('North Korea','Pyongyang'),('Northern Ireland','Belfast'),('Ukraine','Kiev'),('Israel','Jerusalem'),
 ('the Seychelles','Victoria'),('the Maldives','Male'),('Luxembourg','Luxembourg'),('Singapore','Singapore'),('Kuwait','Kuwait'),('Panama','Panama'),('Guatemala','Guatemala'),('Monaco','Monaco')]   # 08.11 evening: all capitals single-token in 5 tokenizers
LANG_V3=[('Vietnam','Vietnamese'),('Iceland','Icelandic'),('Israel','Hebrew'),('India','Hindi'),('Ukraine','Ukrainian'),('Romania','Romanian'),('Croatia','Croatian'),('Serbia','Serbian'),
 ('Armenia','Armenian'),('Ireland','Irish'),('Malaysia','Malay'),('England','English'),('Peru','Spanish'),('Chile','Spanish'),('Argentina','Spanish'),('Iran','Persian'),('Egypt','Arabic'),('Thailand','Thai'),('Austria','German')]
ANT_V3=[('near','far'),('deep','shallow'),('north','south'),('east','west'),('black','white'),('push','pull'),('buy','sell'),('win','lose'),('love','hate'),('begin','end'),('top','bottom'),
 ('inside','outside'),('always','never'),('more','less'),('first','last'),('alive','dead'),('above','below'),('before','after')]
COLORS_V3=[('lemon','yellow'),('carrot','orange'),('ruby','red'),('emerald','green'),('ivory','white'),('charcoal','black'),('sapphire','blue'),('tomato','red'),('lime','green'),('pumpkin','orange'),
 ('lavender','purple'),('mud','brown'),('ash','gray'),('strawberry','red'),('lettuce','green'),('butter','yellow')]
SOUNDS_V3=[('elephant','trumpet'),('bird','tweet'),('pig','grunt'),('monkey','chatter'),('rooster','crow'),('canary','sing'),('dolphin','click'),('mosquito','buzz'),('tiger','roar'),
 ('seal','bark'),('fox','bark'),('calf','moo'),('pony','neigh'),('wasp','buzz'),('whale','sing'),('gull','cry'),('hummingbird','hum'),('ox','low'),('sparrow','tweet'),('lark','sing'),
 ('nightingale','sing'),('hippo','grunt'),('hog','grunt'),('chimp','chatter'),('squirrel','chatter'),('hornet','buzz'),('fly','buzz'),('puppy','bark'),('panther','roar'),('leopard','roar'),('jaguar','roar')]   # 08.11 evening: sounds single-token in 5 tokenizers
NUMS_V3=['thirteen','fourteen','fifteen','sixteen','seventeen','eighteen','nineteen','twenty']
THINGS_V3=['party','dinner','vacation','course','lesson','tour','wedding','picnic','seminar','performance','play','film','cruise','camp']
EMO_V3=[('won the race','happy','sad'),('failed the test','sad','happy'),('got a new bike','happy','sad'),('lost the wallet','sad','happy'),('received a gift','happy','sad'),('dropped the cake','sad','happy'),
 ('met an old friend','happy','sad'),('missed the party','sad','happy'),('fixed the car','happy','sad'),('crashed the car','sad','happy'),('won the award','happy','sad'),('lost the money','sad','happy')]
VERBS_V3=[('talk','talked'),('work','worked'),('laugh','laughed'),('help','helped'),('climb','climbed'),('push','pushed'),('pull','pulled'),('kick','kicked'),('fix','fixed'),('look','looked'),('start','started'),('turn','turned'),('learn','learned'),('listen','listened'),('wait','waited')]
MONTH_TPL_V3=['Months:','The calendar shows','Season:','From','Calendar:','Next:']
COPY_WORDS=['red','blue','cat','tree','moon','fish','door','star','book','rain','song','gold','salt','wind','fire','lamp']

def generate_v3():
    """v3 battery: same tasks/templates as v2 with larger, disjoint entity inventories; gender_analogy in both directions;
    copy_seq with two target positions; emotion 20 events; numbers 20 words; months 6 templates. Rows carry battery='v3'."""
    o=[];E=lambda *a:dict(_ex(*a),battery='v3')
    NOUNS3=NOUNS+NOUNS_V3;PLACES3=PLACES+PLACES_V3;OBJ_PL3=OBJ_PL+OBJ_PL_V3;MALE3=MALE+MALE_V3;FEMALE3=FEMALE+FEMALE_V3;GN3=GENDER_NOUNS+GENDER_NOUNS_V3
    OBJ3=OBJ+OBJ_V3;CAP3=CAPITALS+CAPITALS_V3;LANG3=LANG+LANG_V3;ANT3=ANT+ANT_V3;COL3=COLORS+COLORS_V3;SND3=SOUNDS+SOUNDS_V3;NUMS3=NUMS+NUMS_V3
    THINGS3=THINGS+THINGS_V3;EMO3=EMO+EMO_V3;VERBS3=VERBS+VERBS_V3
    # --- syntax: number agreement (attractor mismatched in number, as in v2)
    for (s,p),(a,ap) in itertools.product(NOUNS3,PLACES3):
        o+=[E('sva_probably','syntax',s,f'The {s} beside the {ap} probably',' is',' are','sg'),E('sva_probably','syntax',s,f'The {p} beside the {a} probably',' are',' is','pl')]
        o+=[E('sva_was','syntax',s,f'Yesterday the {s} near the {ap}',' was',' were','sg'),E('sva_was','syntax',s,f'Yesterday the {p} near the {a}',' were',' was','pl')]
        o+=[E('sva_has','syntax',s,f'The {s} next to the {ap}',' has',' have','sg'),E('sva_has','syntax',s,f'The {p} next to the {a}',' have',' has','pl')]
        o+=[E('sva_simple','syntax',s,f'The {s}',' is',' are','sg'),E('sva_simple','syntax',s,f'The {p}',' are',' is','pl')] if a=='orchard' else []
    for (s,p),(a,ap) in itertools.product(NOUNS3,NOUNS3):
        if s!=a:o+=[E('sva_that','syntax',s,f'The {s} that the {ap} can see',' is',' are','sg'),E('sva_that','syntax',s,f'The {p} that the {a} can see',' are',' is','pl')]
    for (s,p),n in itertools.product(OBJ_PL3,NUMS[1:8]):
        o+=[E('plural_after_num','syntax',s,f'I saw one big',' '+s,' '+p,'sg'),E('plural_after_num','syntax',s,f'I saw {n} big',' '+p,' '+s,'pl')]
    for (v,pst),n in itertools.product(VERBS3,MALE[:10]+FEMALE[:10]):
        s3=v+('es' if v.endswith(('sh','ch','x','s')) else 's')   # v3: correct 3sg (v2 had 'watchs')
        o+=[E('tense','syntax',v,f'Yesterday {n}',' '+pst,' '+s3,'past'),E('tense','syntax',v,f'Every day {n}',' '+s3,' '+pst,'present')]
    # --- gender
    for n in MALE3:
        o+=[E('pronoun_so','gender',n,f'{n} was tired after the long trip, so',' he',' she','male'),E('pronoun_his','gender',n,f'{n} could not find',' his',' her','male'),
            E('pronoun_said','gender',n,f'{n} said that',' he',' she','male'),E('reflexive','gender',n,f'{n} looked at',' himself',' herself','male')]
    for n in FEMALE3:
        o+=[E('pronoun_so','gender',n,f'{n} was tired after the long trip, so',' she',' he','female'),E('pronoun_his','gender',n,f'{n} could not find',' her',' his','female'),
            E('pronoun_said','gender',n,f'{n} said that',' she',' he','female'),E('reflexive','gender',n,f'{n} looked at',' herself',' himself','female')]
    for (m,f),fr in itertools.product(GN3,['The','My','Her','His','That','Our']):
        o+=[E('gender_noun_pronoun','gender',m,f'{fr} {m} said that',' he',' she','male'),E('gender_noun_pronoun','gender',f,f'{fr} {f} said that',' she',' he','female')]
    GA3=GN3+GENDER_PL_V3
    for (m,f),(m2,f2) in itertools.product(GA3,GA3):   # v3: both directions, block = the pair's male noun for both
        if m!=m2:o+=[E('gender_analogy','gender',m,f'{m2} is to {f2} as {m} is to',' '+f,' '+m,'female'),E('gender_analogy','gender',m,f'{f2} is to {m2} as {f} is to',' '+m,' '+f,'male')]
    # --- logic / negation (1 yes : 2 no per (object, pair), as in v2 -> min class share 1/3 >= 0.3)
    for o_,(x,y) in itertools.product(OBJ3,PAIRS):
        o+=[E('yesno','logic',o_,f'Statement: The {o_} is {x}.\nQuestion: Is the {o_} {x}?\nAnswer:',' Yes',' No','yes'),
            E('yesno','logic',o_,f'Statement: The {o_} is not {x}.\nQuestion: Is the {o_} {x}?\nAnswer:',' No',' Yes','no'),
            E('yesno','logic',o_,f'Statement: The {o_} is {x}.\nQuestion: Is the {o_} {y}?\nAnswer:',' No',' Yes','no'),
            E('truefalse','logic',o_,f'The {o_} is {x}. True or false: the {o_} is {x}. Answer:',' True',' False','true'),
            E('truefalse','logic',o_,f'The {o_} is {x}. True or false: the {o_} is {y}. Answer:',' False',' True','false')]
    # --- facts
    for (c,cap),(c2,cap2) in itertools.product(CAP3,CAP3):
        if c!=c2 and cap!=cap2:o.append(E('capital','facts',c,f'The capital of {c} is',' '+cap,' '+cap2,cap))
    for (c,l),(c2,l2) in itertools.product(LANG3,LANG3):
        if c!=c2 and l!=l2:o.append(E('language','facts',c,f'People in {c} speak',' '+l,' '+l2,l))
    for (t,col),(t2,col2) in itertools.product(COL3,COL3):
        if col!=col2:o.append(E('color','facts',t,f'The color of the {t} is',' '+col,' '+col2,col))
    for (a,s),(a2,s2) in itertools.product(SND3,SND3):
        if a!=a2 and s!=s2:o.append(E('animal_sound','facts',a,f'The {a} goes',' '+s,' '+s2,s))
    # --- lexical semantics
    for (x,y),(x2,y2) in itertools.product(ANT3,ANT3):
        if x!=x2 and y!=y2:o.append(E('antonym','lexical',x,f'The opposite of {x} is',' '+y,' '+y2,y))
    for thing,(pa,na) in itertools.product(THINGS3,zip(POS_ADJ,NEG_ADJ)):
        o+=[E('sentiment','lexical',thing,f'The {thing} was {pa}. Overall, my experience was',' good',' bad','pos'),
            E('sentiment','lexical',thing,f'The {thing} was {na}. Overall, my experience was',' bad',' good','neg')]
    for (ev,good,bad),n in itertools.product(EMO3,MALE[:12]+FEMALE[:12]):
        o.append(E('emotion','lexical',ev,f'{n} {ev}, so {n} felt',' '+good,' '+bad,good))
    # --- sequences
    for i in range(7):
        a,b,c,d=DAYS[i],DAYS[(i+1)%7],DAYS[(i+2)%7],DAYS[(i+3)%7]
        for st in ['Today is','The meeting moved from','Every week:','Schedule:','We met on','Open on']:
            o.append(E('days','sequence',a,f'{st} {a}, {b},',' '+c,' '+d,c))
    for i in range(12):
        a,b,c,d=MONTHS[i],MONTHS[(i+1)%12],MONTHS[(i+2)%12],MONTHS[(i+3)%12]
        for st in MONTH_TPL_V3:
            o.append(E('months','sequence',a,f'{st} {a}, {b},',' '+c,' '+d,c))
    for i in range(len(NUMS3)-3):
        a,b,c,d=NUMS3[i],NUMS3[i+1],NUMS3[i+2],NUMS3[i+3]
        for st in ['Count:','Numbers:','She counted','We said','He wrote']:
            o.append(E('numbers','sequence',a,f'{st} {a}, {b},',' '+c,' '+d,c))
    for i in range(22):
        a,b,c,d=LETTERS[i:i+4]
        for st in ['Letters:','Alphabet:','He typed','Sequence:']:
            o.append(E('letters','sequence',a,f'{st} {a} {b}',' '+c,' '+d,c))
    for a,b in itertools.product(range(1,9),range(1,9)):
        if a+b<10:o.append(E('addition','sequence',str(a),f'{a} + {b} =',' '+str(a+b),' '+str(a+b+1),str(a+b)))
    for y in range(1710,1990,7):
        yy=y%100
        if 2<yy<97:o.append(E('greater_than','sequence',str(y//10),f'The war lasted from the year {y} to the year {y//100}',str(yy+1).zfill(2),str(yy-1).zfill(2),'gt'))
    # --- reasoning / copying
    for a,b in itertools.permutations(MALE[:10]+FEMALE[:10],2):
        o.append(E('ioi','reasoning',a,f'When {a} and {b} went to the store, {b} gave a drink to',' '+a,' '+b,a))
    rng=random.Random(5)
    for k in range(240):   # v3: two target positions -> two classes (p3: 4th word after 3 repeated, p2: 3rd word after 2 repeated)
        w=rng.sample(COPY_WORDS,5)
        if k%2==0:o.append(E('copy_seq','reasoning',w[0],f'{w[0]} {w[1]} {w[2]} {w[3]} {w[4]} {w[0]} {w[1]} {w[2]}',' '+w[3],' '+w[4],'p3'))
        else:o.append(E('copy_seq','reasoning',w[0],f'{w[0]} {w[1]} {w[2]} {w[3]} {w[4]} {w[0]} {w[1]}',' '+w[2],' '+w[3],'p2'))
    return o

def _v3_order(task,block):return hashlib.sha256(f'v3|{task}|{block}'.encode()).hexdigest()
def v3_n_test(B):
    """TEST block count for a task with B lexical blocks: >= ceil(0.3*B); >= 10 when the inventory allows while leaving
    >= V3_MIN_FIT_BLOCKS blocks for FIT. B=7 -> 3, 8 -> 4, 12 -> 8, 14..33 -> 10, 35 -> 11, 56 -> 17."""
    if B<=1:return 0
    frac=math.ceil(V3_TEST_FRAC*B)
    if B>V3_MIN_FIT_BLOCKS:return max(frac,min(V3_MIN_TEST_BLOCKS,B-V3_MIN_FIT_BLOCKS))
    return frac
def split_v3(rows):
    """Deterministic, class-stratified TEST/FIT assignment of lexical blocks per task. Returns dict (task, block) -> 'TEST'|'FIT'.
    Strata = blocks whose rows have a single class (one stratum per class) + 'mixed' (blocks with >1 class, which carry both
    classes by construction). n_test blocks are allocated to strata proportionally (largest remainder, >=1 per stratum when
    possible); within a stratum blocks are taken in sha256('v3|task|block') order. If FIT would keep < V3_MIN_FIT_ROWS rows,
    TEST blocks are released (last in order first) down to ceil(0.3*B)."""
    by={}
    for r in rows:by.setdefault(r['task'],{}).setdefault(r['block'],[]).append(r['cls'])
    out={}
    for t,blocks in by.items():
        B=len(blocks);n_test=v3_n_test(B)
        strata={}
        for b,cl in blocks.items():
            s=set(cl);strata.setdefault(next(iter(s)) if len(s)==1 else 'mixed',[]).append(b)
        for s in strata:strata[s].sort(key=lambda b:_v3_order(t,b))
        names=sorted(strata);sizes={s:len(strata[s]) for s in names}
        quota={s:n_test*sizes[s]/B for s in names};alloc={s:int(math.floor(quota[s])) for s in names}
        if n_test>=len(names):
            for s in names:alloc[s]=max(alloc[s],1)
        rem=n_test-sum(alloc.values())
        for s in sorted(names,key=lambda s:-(quota[s]-math.floor(quota[s]))):
            if rem<=0:break
            if alloc[s]<sizes[s]:alloc[s]+=1;rem-=1
        while sum(alloc.values())>n_test:   # min-1 rule may overshoot
            s=max(names,key=lambda s:alloc[s]-quota[s]);alloc[s]-=1
        test_order=[]   # interleave strata so that releasing from the end keeps stratification
        for i in range(max(alloc.values()) if alloc else 0):
            for s in names:
                if i<alloc[s]:test_order.append(strata[s][i])
        rows_per_block={b:len(cl) for b,cl in blocks.items()};total=sum(rows_per_block.values());frac=math.ceil(V3_TEST_FRAC*B)
        while len(test_order)>frac and total-sum(rows_per_block[b] for b in test_order)<V3_MIN_FIT_ROWS:test_order.pop()
        ts=set(test_order)
        for b in blocks:out[(t,b)]='TEST' if b in ts else 'FIT'
    return out
def v2_blocks(task=None):
    """Blocks used by the legacy battery (any split); a v3 row whose block is not here is lexically new for all old atlases."""
    s={}
    for e in generate():s.setdefault(e['task'],set()).add(e['block'])
    return s if task is None else s.get(task,set())
def battery_info(version=3):
    """Per-task composition of the battery BEFORE tokenizer filtering (model-independent): blocks, TEST blocks, class shares,
    flags MAX_BLOCKS_LT_10 / SINGLE_CLASS_DESIGN / CLASS_IMBALANCE_TEST (min class share < 0.3 among 2-class tasks)."""
    if version==2:rows=generate();sp={(e['task'],e['block']):split(e['block'],e['task']) for e in rows}
    else:rows=generate_v3();sp=split_v3(rows)
    info={}
    for e in rows:
        d=info.setdefault(e['task'],dict(blocks=set(),test_blocks=set(),cls_test={},cls_fit={},n_test=0,n_fit=0))
        d['blocks'].add(e['block']);s=sp[(e['task'],e['block'])]
        if s=='TEST':d['test_blocks'].add(e['block']);d['n_test']+=1;d['cls_test'][e['cls']]=d['cls_test'].get(e['cls'],0)+1
        else:d['n_fit']+=1;d['cls_fit'][e['cls']]=d['cls_fit'].get(e['cls'],0)+1
    out={}
    for t,d in sorted(info.items()):
        ncls=len(set(d['cls_test'])|set(d['cls_fit']));flags=[]
        if len(d['test_blocks'])<V3_MIN_TEST_BLOCKS:flags.append('MAX_BLOCKS_LT_10' if len(d['blocks'])<V3_MIN_TEST_BLOCKS+V3_MIN_FIT_BLOCKS else 'TEST_BLOCKS_LT_10')
        if ncls<2:flags.append('SINGLE_CLASS_DESIGN')
        share=(min(d['cls_test'].values())/d['n_test']) if d['n_test'] and d['cls_test'] else None
        if ncls==2 and (share is None or share<V3_MIN_CLASS_SHARE):flags.append('CLASS_IMBALANCE_TEST')
        if len(d['cls_test'])<ncls:flags.append('TEST_MISSING_CLASS')
        out[t]=dict(version=version,blocks=len(d['blocks']),test_blocks=len(d['test_blocks']),fit_blocks=len(d['blocks'])-len(d['test_blocks']),n_test=d['n_test'],n_fit=d['n_fit'],
                    classes=ncls,cls_test=dict(sorted(d['cls_test'].items())),min_class_share_test=share,flags=flags)
    return out
def check_v3_disjoint():
    """Assert the v3 extension lists are disjoint from v2, data/paper_L (paper_gen), stream_atlas N2/P2, confirm_strict and blank_test.CAP."""
    from atlas import paper_gen as PG
    from atlas.stream_atlas import N2,P2
    from atlas import confirm_strict as CS
    from atlas.blank_test import CAP as BCAP,LANG as BLANG
    from atlas.yesno_massive import FRESH_OBJ
    flat=lambda L:{w for p in L for w in (p if isinstance(p,tuple) else (p,))}
    old=dict(nouns=flat(NOUNS)|flat(N2)|flat(PG.NOUNS2)|flat(CS.N2),places=flat(PLACES)|flat(P2)|flat(PG.PLACES2)|flat(CS.P2),
             obj=set(OBJ)|flat(OBJ_PL)|set(PG.OBJ2)|set(CS.OB)|set(FRESH_OBJ),names=set(MALE+FEMALE+PG.MALE2+PG.FEMALE2+CS.FF+CS.MM),
             gender=flat(GENDER_NOUNS)|flat(PG.GENDER2),countries={c for c,_ in CAPITALS}|{c.replace('the ','') for c,_ in PG.CAPITALS2}|{c for c,_ in BCAP}|{c for c,_ in CS.CAP},
             cities={c for _,c in CAPITALS}|{c for _,c in PG.CAPITALS2}|{c for _,c in BCAP}|{c for _,c in CS.CAP},adj=flat(PAIRS)|flat(ANT)|flat(PG.PAIRS2)|flat(CS.PR),
             things=set(THINGS)|set(PG.THINGS2),emo={e for e,_,_ in EMO},verbs=flat(VERBS),colors_subj={s for s,_ in COLORS},animals={a for a,_ in SOUNDS},lang_countries={c for c,_ in LANG}|{c for c,_ in BLANG})
    new=dict(nouns=flat(NOUNS_V3),places=flat(PLACES_V3),obj=set(OBJ_V3)|flat(OBJ_PL_V3),names=set(MALE_V3+FEMALE_V3),gender=flat(GENDER_NOUNS_V3)|flat(GENDER_PL_V3),countries={c for c,_ in CAPITALS_V3},
             cities={c for _,c in CAPITALS_V3},adj=flat(ANT_V3),things=set(THINGS_V3),emo={e for e,_,_ in EMO_V3},verbs=flat(VERBS_V3),colors_subj={s for s,_ in COLORS_V3},animals={a for a,_ in SOUNDS_V3},lang_countries={c for c,_ in LANG_V3})
    bad={k:sorted(old[k]&new[k]) for k in new if old[k]&new[k]}
    # LANG_V3 may reuse v2 CAPITALS countries (Iran, Egypt, Thailand, Austria) but must not touch paper_L / blank / strict countries
    bad_lang=sorted({c for c,_ in LANG_V3}&({c.replace('the ','') for c,_ in PG.CAPITALS2}|{c for c,_ in CS.CAP}))
    if bad_lang:bad['lang_vs_fresh_countries']=bad_lang
    assert not bad,bad
    return {k:len(v) for k,v in new.items()}

def build(atlas,max_per_task=400,seed=0,tasks=None,version=DEFAULT_VERSION):
    """Rows with token ids for this model's tokenizer (single-token pos/neg only), split assigned, shuffled and truncated per
    (task, split). version=2: legacy (identical to all runs before 2026-11-08). version=3: generate_v3 + split_v3; the per-split
    truncation is block-balanced (round-robin over blocks after the seeded shuffle) so max_per_task cannot drop TEST blocks."""
    rng=random.Random(seed);rows=[]
    if version==2:
        gen=generate();sp=None
    elif version==3:
        gen=generate_v3();sp=split_v3(gen)
    else:raise ValueError(f'battery version {version}')
    for e in gen:
        if tasks and e['task'] not in tasks:continue
        p=atlas.token_id(e['pos']);n=atlas.token_id(e['neg'])
        if p is None or n is None or p==n:continue
        rows.append(dict(e,pos_id=p,neg_id=n,split=(split(e['block'],e['task']) if sp is None else sp[(e['task'],e['block'])]),ids=atlas.ids([e['text']])[0]))
    by={}
    for r in rows:by.setdefault((r['task'],r['split']),[]).append(r)
    final=[]
    for k,v in sorted(by.items()):
        rng.shuffle(v)
        if version==2 or len(v)<=max_per_task:final+=v[:max_per_task];continue
        bl={}
        for r in v:bl.setdefault(r['block'],[]).append(r)
        order=sorted(bl,key=lambda b:_v3_order(k[0],b));pick=[]
        for i in range(max(len(x) for x in bl.values())):
            for b in order:
                if i<len(bl[b]):pick.append(bl[b][i])
            if len(pick)>=max_per_task:break
        final+=pick[:max_per_task]
    return final
