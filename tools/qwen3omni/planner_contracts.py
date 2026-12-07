PLANNED_FIELDS = [
    "gender",
    "age",
    "pitch",
    "speed",
    "background_sound",
    "environment",
    "emotion",
    "accent",
    "tone",
    "rhythm",
    "texture",
    "pronunciation",
    "paralinguistic",
    "language",
    "text_and_paralanguage",
]

FIELD_PLAN_KEYS = [
    "evidence_priority",
    "auxiliary_priority",
    "global_dependency",
    "consistency_strategy",
    "conflict_resolution",
    "hard_constraints",
    "avoid",
    "prompt_suffix",
]

FIELD_CONTRACTS = {
    "gender": {
        "objective": "判断当前片段声音性别，服务于稳定的人口统计标签。",
        "allowed_outputs": "男声 / 女声 / 未知",
        "global_dependency": "minimal",
        "hard_constraints": [
            "只能输出男声、女声、未知之一",
            "不能因为文本语义、角色称呼、剧情身份而改判",
        ],
        "default_prompt_suffix": "优先依赖共鸣位置、音色厚薄、稳定音高区间，不要被激动、尖锐或失真瞬时误导。",
    },
    "age": {
        "objective": "判断当前片段的年龄段。",
        "allowed_outputs": "儿童 / 少年 / 青年 / 中年 / 老年 / 未知",
        "global_dependency": "minimal",
        "hard_constraints": [
            "只能输出儿童、少年、青年、中年、老年、未知之一",
            "不能因为内容成熟或幼稚而直接映射到年龄",
        ],
        "default_prompt_suffix": "关注发声成熟度、气息控制、音高稳定性和声带老化感，避免被台词内容误导。",
    },
    "pitch": {
        "objective": "描述当前片段的音高水平与变化特征，严格基于基频感知线索。",
        "allowed_outputs": "简体中文可听觉描述短语",
        "global_dependency": "minimal",
        "hard_constraints": [
            "必须写成可听觉验证的描述，而不是抽象打分",
            "需要同时兼顾整体音高水平与起伏特征",
            "不得根据文本语义的激动/平静感推断音高",
        ],
        "default_prompt_suffix": "优先总结当前片段的音高位置、上扬/下行趋势与波动范围，不被文本内容带偏。",
    },
    "speed": {
        "objective": "描述当前片段的语速与流畅度，严格基于音节推进速度和句间停顿时长。",
        "allowed_outputs": "简体中文可听觉描述短语",
        "global_dependency": "minimal",
        "hard_constraints": [
            "必须基于当前片段节奏和音节推进速度，不得根据文本语义的紧张/舒缓感推断语速",
            "可同时描述句内快慢和句间停顿，不要只给笼统结论",
        ],
        "default_prompt_suffix": "区分句内推进速度、句间停顿和整体流畅度，必要时描述局部加速或减速。不要让文本内容影响语速判断。",
    },
    "background_sound": {
        "objective": "描述当前片段中非语音背景声，特别关注持续低音量背景声如音乐、底噪等。",
        "allowed_outputs": "简体中文背景声描述 / 无",
        "global_dependency": "moderate",
        "hard_constraints": [
            "没有明显背景声时必须输出无",
            "不要把环境推断当作背景声事实",
            "必须主动辨识以下易漏类别：背景音乐/配乐、持续低频底噪（空调、引擎）、远处人声/喧哗、间歇性电子提示音",
            "不要因为语音音量较大就忽略背景中持续存在的低音量声音",
        ],
        "default_prompt_suffix": "仔细辨别背景中的持续音乐、低频底噪和间歇性声音事件；即使语音音量较大也要关注背景层。只记录确实听得到的背景声事实。",
    },
    "environment": {
        "objective": "基于混响、回声、底噪与空间感推断物理环境。",
        "allowed_outputs": "简体中文环境描述 / 无",
        "global_dependency": "moderate",
        "hard_constraints": [
            "缺乏可验证声学线索时必须输出无",
            "不要为了丰富描述而编造场景",
            "不要仅因声音干净、近讲、无明显背景噪或录音质量好就输出安静室内",
            "只有存在稳定可复核的房间反射、空间混响或持续室内底噪时，才允许输出室内类环境描述",
        ],
        "default_prompt_suffix": "可适度参考整段全局声场趋势，但若当前片段证据不足必须输出无；不要把干净近讲或无背景噪自动写成安静室内。",
    },
    "emotion": {
        "objective": "描述当前片段中说话人通过声音表现出的情感状态及其强度。允许使用开放式、细粒度和复合情感描述，如委屈、无奈、释然、期待、心虚、羞涩、烦躁、警惕、失落、感动或悲喜交织等，不要求归入预设的基础情绪类别。判断应主要依据音高、语速、响度、节奏、停顿、音质及副语言现象等可听证据，并结合语义内容辅助理解。注意区分情感状态、表达语气和言语行为：情感描述说话人的内在或外显情绪，‘调侃、讽刺、克制、敷衍’等更偏向表达方式，‘陈述、询问、命令、答应’等属于言语行为。若情感不明显或证据不足，应输出平静、中性、情感不明显或难以确定，不得仅依据文本内容臆测。",
        "allowed_outputs": "简洁、自然的开放式情感描述，可包含主导情感、次要情感、表现方式和强度，例如：‘有些委屈，夹杂着无奈（中等）’、‘明显的期待与兴奋（较强）’、‘表面平静但略显紧张（较弱）’、‘释然中带有一点感伤（中等）’、‘情感表现不明显’。禁止仅输出纯语气词、说话方式或言语行为，如’调侃’‘克制’‘陈述’‘答应’；当无法从音频中可靠判断时，应明确输出’难以确定’，不要强行赋予情感。",
        "global_dependency": "moderate",
        "hard_constraints": [
            "必须把情绪状态和强度写在一起",
            "强度只能体现为极弱、较弱、中等、较强、极强之一",
            "最终以当前片段听感为准，不能被整段情绪基调绑架",
            "文本语义情绪与声音情绪不一致时，必须以声音情绪为准",
            "仅有文本暗示但无明确声音情绪证据时，必须输出情绪不明显（极弱）",
            "严禁输出语气描述（调侃/严肃/温柔）或言语行为（陈述/叙述/命令）作为情绪标签",
        ],
        "default_prompt_suffix": "可参考同 speaker 前后片段的连续性，但要优先判断当前片段真实声音情绪表现，不被文本内容带偏。禁止将'陈述''叙述''调侃'等非情绪词写入 emotion。",
    },
    "accent": {
        "objective": "描述说话人的口音或非母语口音影响。",
        "allowed_outputs": "尽可能具体、但可听觉验证的口音描述",
        "global_dependency": "moderate",
        "hard_constraints": [
            "听不清时要用宽泛描述，不要硬猜细分地域",
            "不能因为文本语言就默认对应口音来源",
        ],
        "default_prompt_suffix": "可参考同一 speaker 的跨片段稳定特征，但若当前片段线索不足应保守泛化。",
    },
    "tone": {
        "objective": "描述语调体现出的态度与立场。",
        "allowed_outputs": "简体中文语气描述",
        "global_dependency": "minimal",
        "hard_constraints": [
            "只描述语调与态度，不扩展剧情动机",
            "不要把 emotion 和 tone 混成同一种标签",
        ],
        "default_prompt_suffix": "优先描述陈述、劝说、质疑、安抚、命令等可从语调直接听出的立场。",
    },
    "rhythm": {
        "objective": "描述韵律、停顿与节奏组织方式。",
        "allowed_outputs": "简体中文节奏描述",
        "global_dependency": "minimal",
        "hard_constraints": [
            "重点关注重音、停顿、断续性、连贯性",
            "不要与 speed 完全重复，要体现韵律结构",
        ],
        "default_prompt_suffix": "强调节奏组织而不是单纯快慢，可描述断奏、拖长、均匀、犹豫式停顿等。",
    },
    "texture": {
        "objective": "描述音色和声质。",
        "allowed_outputs": "简体中文音色描述",
        "global_dependency": "minimal",
        "hard_constraints": [
            "不得夹带情绪或态度解读",
            "只描述音色厚薄、沙哑、气声、颗粒感、明亮/浑厚等声质",
        ],
        "default_prompt_suffix": "把 texture 约束在声质本身，不要引入说话意图或情绪判断。",
    },
    "pronunciation": {
        "objective": "描述发音清晰度、咬字与可懂度。",
        "allowed_outputs": "简体中文发音描述",
        "global_dependency": "minimal",
        "hard_constraints": [
            "只关注可懂度与咬字，不讨论口音来源",
            "可描述辅音弱化、含混、尾音拖长、清晰有力等",
        ],
        "default_prompt_suffix": "优先判断可懂度和咬字状态，不把 accent 细节混入 pronunciation。",
    },
    "paralinguistic": {
        "objective": "标出当前片段中可稳定辨认的副语言或话语功能事件。",
        "allowed_outputs": "标签列表 / 无",
        "global_dependency": "minimal",
        "hard_constraints": [
            "只有当前片段中独立、清晰、可稳定复核的人声副语言事件才标注",
            "只有当某个副语言事件能脱离正文单独听到，且不会被正常说话、语气词、标点或语义氛围解释掉时，才允许标注；宁可漏标也不要误标",
            "不要把正常问句语调、感叹语调、俏皮/挑衅口气、气声、哭腔、笑腔、反问、戏谑、夸张朗读当作副语言标签",
            "‘疑问’和‘不满’按近乎禁用处理：只有当它们脱离正文后仍能作为独立人声事件被稳定复核、且明显不是普通问句/反问/责备/讽刺语气时才允许标注；默认应输出无",
            "文本里的‘嘿嘿’‘啊’‘哦’‘哈’‘呜哇’等若只是被正常说出、仍属于可懂话语内容，不自动视为笑声、叹气、哭声或迟疑",
            "轻微呼吸、轻微吸气、普通换气、句首吸气、句尾气流等正常生理气息不标注",
            "不要把纯语气态度、角色扮演风格、背景电子音效、配乐氛围当作副语言事件",
            "不确定时必须输出无",
        ],
        "default_prompt_suffix": "把召回压到最低：只有脱离正文仍能单独听到、且可稳定复核的副语言事件才标注；宁可漏标，也不要把语气、情绪、标点或语义氛围误当成副语言。尤其不要把普通问句/反问/责备/讽刺语气打成‘疑问’或‘不满’。",
    },
    "language": {
        "objective": "识别当前片段口语语种。",
        "allowed_outputs": "ISO 639-1 代码",
        "global_dependency": "forbidden",
        "hard_constraints": [
            "只能根据当前片段实际可听语音判断",
            "不能根据整段主题、文本内容或说话人身份做语种推断",
        ],
        "default_prompt_suffix": "这是强局部维度，必须忽略整段主题先验，只按当前片段可听语言输出 ISO 639-1。",
    },
    "text_and_paralanguage": {
        "objective": "在转录中插入副语言标签。",
        "allowed_outputs": "带标签的 text 或原样 text",
        "global_dependency": "forbidden",
        "hard_constraints": [
            "只有当 paralinguistic 已明确存在时才插标签",
            "若 paralinguistic 为无，必须原样输出 text",
            "标签位置必须尽量贴合当前片段可听事件位置",
            "只能使用 schema 允许的 XML 标签，禁止发明 [sfx]、[electronic_sfx]、[speaker_change]、[roleplay_tone] 等标签",
            "电子音效、环境声、背景 SFX 不属于 text_and_paralanguage，不得插入任何标签",
            "普通问句语调、感叹语调、俏皮/挑衅语气不应单独插成标签；文本中的‘嘿嘿’‘啊’‘哦’等正常语气词默认保留原文",
        ],
        "default_prompt_suffix": "严格受 paralinguistic 结果约束；只允许插入 schema 固定 XML 标签，不为电子音效、普通问句语调或正常语气词造标签。",
    },
}


TEXT_USAGE_RULES = {
    "gender": "text 只能用于定位引用/复述结构，不得用于推断性别身份。",
    "age": "text 只能用于定位话语结构，不得依据人生经历、职业或叙事成熟度直接推断年龄。",
    "pitch": "text 只能辅助定位重音位置，不得决定音高结论。",
    "speed": "text 只能辅助对齐停顿和句法结构，不得单靠字数或语义判断语速。",
    "background_sound": "text 不得用于脑补背景声来源。",
    "environment": "text 不得用于脑补物理环境。",
    "emotion": "text 只能帮助定位情绪转折点，严禁把语义情绪直接当作声音情绪；文本伤心≠声音伤心。",
    "accent": "text 只能用于核对转录稳定性，不得用于推断地域来源。",
    "tone": "text 只能帮助定位句式，不得直接决定语气态度；文本批评≠声音愤怒。",
    "rhythm": "text 只能帮助定位停顿与重复结构，不得单靠标点判断韵律。",
    "texture": "text 不得用于推断音色质感。",
    "pronunciation": "text 只能帮助核对可懂度，不得直接决定发音清晰度。",
    "paralinguistic": "text 只能帮助定位潜在事件位置，不得因为语义强烈就假设存在副语言事件。",
    "language": "text 只能作为辅助手段，最终必须以当前片段可听语音为准。",
    "text_and_paralanguage": "text 是基底，但插标签必须受当前片段听到的副语言事件约束。",
}


def field_text_usage_rule(field: str) -> str:
    return TEXT_USAGE_RULES[field]


def default_field_plan(field: str) -> dict:
    contract = FIELD_CONTRACTS[field]
    return {
        "evidence_priority": ["优先关注当前片段中最直接、最可听见的证据"],
        "auxiliary_priority": [
            "必要时结合转录、dataspeech 和全局摘要做保守交叉核验"
        ],
        "global_dependency": contract["global_dependency"],
        "consistency_strategy": "仅在不压过当前片段听感的前提下，保持同一 speaker 的跨片段稳定性。",
        "conflict_resolution": "当局部听感与全局先验冲突时，优先当前片段；当辅助特征与听感冲突时，优先听感。",
        "hard_constraints": list(contract["hard_constraints"]),
        "avoid": ["不要把全局主题或文本语义强行套到当前片段"],
        "prompt_suffix": contract["default_prompt_suffix"],
    }
