"""New supplementary experiment runner; no historical CPU results are reconstructed."""
import argparse
import ast
import collections
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'
REVISION = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
EXAM = ROOT / 'data/正式考卷200题'
MODEL_DIR = Path(os.environ.get('CEVAL_MODEL_DIR', str(ROOT / 'models/Qwen2.5-1.5B-Instruct')))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        Path(path).write_text('', encoding='utf-8-sig')
        return
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def original_function(name):
    # Only the selected original pure function is evaluated. No torch import needed.
    import re
    module = ast.parse((ROOT / 'run_eval.py').read_text(encoding='utf-8-sig'))
    fn = next(x for x in module.body if isinstance(x, ast.FunctionDef) and x.name == name)
    ns = {'re': re}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), 'original_run_eval.py', 'exec'), ns)
    return ns[name]


def dataset():
    manifest = json.loads((EXAM / '抽题记录.json').read_text(encoding='utf-8-sig'))
    for name, expected in manifest['SHA256'].items():
        if sha(EXAM / name) != expected:
            raise ValueError('固定正式卷哈希不一致: ' + name)
    questions = read_csv(EXAM / '正式考卷.csv')
    answers = {(x['subject'], x['id']): x['answer'] for x in read_csv(EXAM / '标准答案.csv')}
    keys = [(x['subject'], x['id']) for x in questions]
    counts = collections.Counter(x['subject'] for x in questions)
    if len(keys) != 200 or len(set(keys)) != 200 or set(keys) != set(answers):
        raise ValueError('正式卷题号不完整或重复')
    if len(counts) < 5 or min(counts.values()) < 20:
        raise ValueError('学科规模不合格')
    examples = read_csv(ROOT / 'data/正式卷同科例题10道.csv')
    import unicodedata
    def norm(text):
        return ''.join(unicodedata.normalize('NFKC', text).split())
    exam_texts = {norm(x['question']) for x in questions}
    if any(x['split'] != 'dev' or norm(x['question']) in exam_texts for x in examples):
        raise ValueError('例题来源或卷外条件不合格')
    return questions, answers, {x['subject']: x for x in examples}, manifest


def prompt(row, mode, examples):
    base = original_function('make_prompt')(row)
    if mode == 'baseline':
        return base
    if mode == 'strict':
        return '格式约束：不得输出解释、分析或其他文字，只能输出“最终答案：X”。\n' + base
    if mode == 'role':
        return '你是一名' + row['学科'] + '学科专家。\n' + base
    if mode == 'fewshot1':
        s = examples[row['subject']]
        options = '\n'.join(k + '. ' + s[k] for k in 'ABCD')
        return '同学科示例：\n' + s['question'] + '\n' + options + '\n最终答案：' + s['answer'] + '\n\n' + base
    raise ValueError(mode)


def config(name):
    cfg = json.loads((HERE / 'configs' / (name + '.json')).read_text(encoding='utf-8'))
    if cfg['calls'] not in [1, 2, 5] or cfg['generation']['max_new_tokens'] != 48:
        raise ValueError('配置调用次数或生成长度不符合本补充协议')
    if cfg['calls'] > 1 and not cfg['generation']['do_sample']:
        raise ValueError('投票需使用采样')
    return cfg


def vote(choices):
    counts = collections.Counter(x for x in choices if x in 'ABCD' and len(x) == 1)
    if not counts:
        return '', '全部解析失败'
    winners = [k for k, v in counts.items() if v == max(counts.values())]
    if len(winners) == 1:
        return winners[0], '唯一最高票'
    if choices[0] in winners:
        return choices[0], '平票取首次答案'
    return '', '平票无法裁决'


def dry_run():
    rows, answers, examples, meta = dataset()
    out = HERE / '核验结果'
    out.mkdir(exist_ok=True)
    previews = []
    for p in sorted((HERE / 'configs').glob('*.json')):
        cfg = config(p.stem)
        for row in rows:
            text = prompt(row, cfg['prompt'], examples)
            if row['question'] not in text:
                raise ValueError('提示缺少正式题')
        previews.append(dict(配置=p.stem, 状态='配置核验通过，未推理', subject=rows[0]['subject'],
                             id=rows[0]['id'], 完整用户提示=prompt(rows[0], cfg['prompt'], examples)))
    write_csv(out / '新配置提示预览.csv', previews)
    # The parser must reject a bare letter, and aggregation must not receive reference answers.
    extract = original_function('extract')
    assert extract('B') == '' and extract('分析 A\n最终答案：C') == 'C'
    assert vote(['A', 'B']) == ('A', '平票取首次答案')
    assert vote(['', '', '']) == ('', '全部解析失败')
    assert vote(['A', 'B', 'B', 'C', 'B'])[0] == 'B'
    dump(out / '新补配置核验.json', dict(性质='静态数据与配置核验，不是模型实验',
        题数=len(rows), 学科题数=dict(collections.Counter(x['subject'] for x in rows)),
        固定卷SHA256=meta['SHA256'], 配置数=len(previews), 判定='通过', 新实验已运行=False))
    print('数据、7项配置、提示及评分/投票边界核验通过；未进行模型推理。')


def audit_existing():
    extract = original_function('extract')
    formal = read_csv(EXAM / '标准答案.csv')
    reserve = read_csv(ROOT / 'data/备用考卷200题/标准答案.csv')
    truth = {(x['subject'], x['id']): x['answer'] for x in formal + reserve}
    report = []
    for path in sorted((ROOT / 'results').rglob('*.csv')):
        rows = read_csv(path)
        if len(rows) != 200 or not all(k in rows[0] for k in ['模型原话', 'subject', 'id', '答对']):
            continue
        keys = [(x['subject'], x['id']) for x in rows]
        parse_bad = sum(extract(x['模型原话']) != x['提取选项'] for x in rows)
        grade_bad = sum(int(x['答对']) != int(extract(x['模型原话']) == x['标准答案']) for x in rows)
        truth_bad = sum(x['标准答案'] != truth.get((x['subject'], x['id'])) for x in rows)
        passed = len(set(keys)) == 200 and parse_bad == grade_bad == truth_bad == 0
        report.append(dict(文件=path.relative_to(ROOT).as_posix(), 题数=200,
            重算答对=sum(extract(x['模型原话']) == x['标准答案'] for x in rows),
            格式有效率=sum(bool(extract(x['模型原话'])) for x in rows)/200,
            总耗时秒=sum(float(x['耗时秒']) for x in rows),
            解析差异=parse_bad,计分差异=grade_bad,参考答案差异=truth_bad,
            检查结果='通过' if passed else '失败', 性质='核验已有日志，不是个人复现'))
    out = HERE / '核验结果'
    out.mkdir(exist_ok=True)
    write_csv(out / '已有GPU日志重评分.csv', report)
    baseline = read_csv(next((ROOT / 'results/1.5B_备用卷四轮投票').glob('*/ABCD_逐题结果.csv')))
    by_key = {(x['subject'], x['id']): x for x in baseline}
    three = read_csv(next((ROOT / 'results/1.5B_3shot').glob('*/逐题结果.csv')))
    question_by_key = {(x['subject'], x['id']): x for x in read_csv(EXAM / '正式考卷.csv')}
    cases = []
    for x in three:
        if x['答对'] != '0':
            continue
        key = (x['subject'], x['id'])
        old = by_key[key]
        if len(cases) >= 5:
            break
        cases.append(dict(学科=x['学科'],subject=x['subject'],id=x['id'],
            题干=question_by_key[key]['question'],基线原话=old['模型原话'],
            三例题原话=x['模型原话'],提取选项=x['提取选项'],标准答案=x['标准答案'],
            变化='改对变错' if old['答对']=='1' else '两者均错',
            分析='格式失败，按原规则计错' if not x['提取选项'] else '格式有效但选项错误；仅凭字母无法归因知识或推理，应由成员结合题目分析',
            日志=next((ROOT/'results/1.5B_3shot').glob('*/逐题结果.csv')).relative_to(ROOT).as_posix()))
    write_csv(out / '补充5道真实错误案例.csv', cases)
    if not report or any(x['检查结果'] != '通过' for x in report):
        raise ValueError('已有日志核验失败，查看输出')
    print('已核验',len(report),'份200题日志；补充5道错误案例。未进行模型复跑。')


def model_hashes():
    hashes = {}
    for line in (ROOT/'模型文件SHA256.txt').read_text(encoding='utf-8-sig').splitlines():
        if 'models/Qwen2.5-1.5B-Instruct/' not in line:
            continue
        expected, relative = line.split(None, 1)
        path = MODEL_DIR / Path(relative.strip()).name
        if not path.is_file() or sha(path) != expected:
            raise ValueError('模型文件缺失或哈希不符：'+str(path))
        hashes[path.name] = expected
    if len(hashes) != 7:
        raise ValueError('模型清单不完整')
    return hashes


def git_info():
    def get(args):
        try:
            return subprocess.check_output(['git','-C',str(ROOT)]+args,stderr=subprocess.DEVNULL,text=True).strip()
        except (OSError,subprocess.CalledProcessError):
            return None
    return dict(head=get(['rev-parse','HEAD']),status=get(['status','--porcelain','--untracked-files=normal']))


def summarize(directory, cfg, meta):
    calls = read_csv(directory/'calls.csv')
    questions, answers, _, _ = dataset()
    groups = collections.defaultdict(list)
    extract = original_function('extract')
    for x in calls:
        if x['异常状态'] != '正常':
            raise ValueError('包含异常调用，不能生成完整实验成绩')
        groups[(x['subject'],x['id'])].append(x)
    if set(groups) != set(answers):
        raise ValueError('未完成全卷，不能改变分母或输出正式成绩')
    scored = []
    for row in questions:
        key = (row['subject'],row['id'])
        seq = sorted(groups[key],key=lambda x:int(x['调用序号']))
        if [int(x['调用序号']) for x in seq] != list(range(1,cfg['calls']+1)):
            raise ValueError('调用数不完整或重复')
        # Do not use the reference answer for aggregation.
        selected, reason = vote([extract(x['模型原话']) for x in seq])
        truth = answers[key]
        scored.append(dict(学科=row['学科'],subject=row['subject'],split=row['split'],id=row['id'],
            提取选项=selected,标准答案=truth,答对=int(selected==truth),格式有效=int(bool(selected)),
            耗时秒=sum(float(x['耗时秒']) for x in seq),调用次数=len(seq),
            输出token数=sum(int(x['输出token数']) for x in seq),
            达到长度上限调用数=sum(int(x['达到长度上限']) for x in seq),
            异常状态='解析失败' if not selected else '正常',裁决规则=reason,
            完整输入与原始输出='calls.csv；以subject、id、调用序号关联'))
    write_csv(directory/'重评分逐题结果.csv',scored)
    per_subject=[]
    for subject in dict.fromkeys(x['subject'] for x in scored):
        part=[x for x in scored if x['subject']==subject]
        per_subject.append(dict(subject=subject,学科=part[0]['学科'],题数=len(part),答对=sum(x['答对'] for x in part),
            准确率=sum(x['答对'] for x in part)/len(part),格式有效率=sum(x['格式有效'] for x in part)/len(part)))
    write_csv(directory/'重评分各科成绩.csv',per_subject)
    write_csv(directory/'重评分错误案例.csv',[x for x in scored if not x['答对']])
    total=sum(x['耗时秒'] for x in scored)
    stats=dict(状态='全卷完成',实验编号=directory.name,配置=cfg['id'],负责人声明=meta['operator'],
        样本数=200,答对=sum(x['答对'] for x in scored),准确率=sum(x['答对'] for x in scored)/200,
        格式有效率=sum(x['格式有效'] for x in scored)/200,调用次数=len(calls),总耗时秒=total,
        平均单题耗时秒=total/200,输出token总数=sum(x['输出token数'] for x in scored),
        截断调用比例=sum(x['达到长度上限调用数'] for x in scored)/len(calls),git=meta['git'])
    dump(directory/'重评分汇总.json',stats)
    return stats


def run(cfg_name, operator):
    cfg=config(cfg_name)
    rows,answers,examples,manifest=dataset()
    hashes=model_hashes()
    import torch
    import transformers
    from transformers import AutoTokenizer,AutoModelForCausalLM
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('本补充正式协议要求支持BF16的CUDA GPU；不可静默切换设备/精度。')
    # Same BF16 triangular-mask compatibility patch as original notebooks.
    original_triu=torch.triu
    def compatible_triu(value,diagonal=0,*,out=None):
        if value.is_cuda and value.dtype==torch.bfloat16:
            result=original_triu(value.float(),diagonal).to(value.dtype)
            if out is not None:
                out.copy_(result)
                return out
            return result
        return original_triu(value,diagonal,out=out)
    torch.triu=compatible_triu
    tokenizer=AutoTokenizer.from_pretrained(MODEL_DIR,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(MODEL_DIR,local_files_only=True,torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,device_map={'':'cuda'}).eval()
    # Fixed unscored warmup; no use of question answers.
    warm=tokenizer('你好',return_tensors='pt').to('cuda')
    with torch.inference_mode():
        model.generate(**warm,do_sample=False,max_new_tokens=1)
    transformers.set_seed(cfg['seed'])
    out=ROOT/'results/ZRK'/(cfg_name+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    meta=dict(operator=operator,config=cfg,git=git_info(),model=MODEL,revision=REVISION,
        model_hashes=hashes,precision='BF16',device=torch.cuda.get_device_name(0),
        platform=platform.platform(),python=sys.version,torch=str(torch.__version__),
        model_directory=str(MODEL_DIR),
        transformers=transformers.__version__,threads=torch.get_num_threads(),
        data_hashes=manifest['SHA256'],code_sha256=sha(__file__),config_sha256=sha(HERE/'configs'/(cfg_name+'.json')),
        parser_sha256=sha(ROOT/'run_eval.py'),chat_template=tokenizer.chat_template,
        effective_generation=dict(model.generation_config.to_dict(),**cfg['generation']),
        timeout='未配置自动超时；故障中止全次运行，不剔除样本',
        timing='每调用：模板渲染、分词、生成、解码、CUDA同步；不含加载/热身/投票和文件写入')
    dump(out/'实验参数.json',meta)
    fields=['学科','subject','split','id','调用序号','完整输入','模型原话','提取选项','标准答案','答对','耗时秒','输出token数','达到长度上限','异常状态']
    extract=original_function('extract')
    with (out/'calls.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        try:
            for row in rows:
                for index in range(1,cfg['calls']+1):
                    record=dict(学科=row['学科'],subject=row['subject'],split=row['split'],id=row['id'],
                        调用序号=index,完整输入='',模型原话='',提取选项='',标准答案=answers[(row['subject'],row['id'])],
                        答对=0,耗时秒=0,输出token数=0,达到长度上限=0,异常状态='正常')
                    torch.cuda.synchronize();start=time.perf_counter()
                    try:
                        text=tokenizer.apply_chat_template([dict(role='user',content=prompt(row,cfg['prompt'],examples))],tokenize=False,add_generation_prompt=True)
                        record['完整输入']=text
                        inputs=tokenizer(text,return_tensors='pt',add_special_tokens=False).to('cuda')
                        with torch.inference_mode():
                            result=model.generate(**inputs,**cfg['generation'])
                        tokens=result[0,inputs.input_ids.shape[1]:].tolist()
                        raw=tokenizer.decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)
                        torch.cuda.synchronize()
                        record.update(模型原话=raw,提取选项=extract(raw),输出token数=len(tokens),
                            达到长度上限=int(len(tokens)==cfg['generation']['max_new_tokens']))
                        record['答对']=int(record['提取选项']==record['标准答案'])
                    except Exception as error:
                        record['异常状态']=type(error).__name__+': '+str(error)
                        raise
                    finally:
                        record['耗时秒']=time.perf_counter()-start
                        writer.writerow(record);f.flush()
                print(cfg_name,row['subject'],row['id'],flush=True)
        except BaseException as error:
            dump(out/'运行状态.json',dict(状态='未完成，不得作为正式全卷成绩',错误=repr(error)))
            raise
    stats=summarize(out,cfg,meta)
    for source,target in [('重评分逐题结果.csv','逐题结果.csv'),('重评分各科成绩.csv','各科成绩.csv'),('重评分错误案例.csv','错误案例.csv'),('重评分汇总.json','汇总.json')]:
        (out/target).write_bytes((out/source).read_bytes())
    dump(out/'运行状态.json',dict(状态='全卷完成',运行目录=str(out)))
    print(json.dumps(stats,ensure_ascii=False,indent=2))


def compare(base,candidate):
    a=json.loads((base/'实验参数.json').read_text(encoding='utf-8'))
    b=json.loads((candidate/'实验参数.json').read_text(encoding='utf-8'))
    fields=['model_hashes','precision','device','platform','python','torch','transformers','threads','data_hashes','parser_sha256','chat_template','code_sha256']
    mismatch=[k for k in fields if a[k]!=b[k]]
    if mismatch:
        raise ValueError('非研究条件不一致：'+','.join(mismatch))
    sa=summarize(base,a['config'],a);sb=summarize(candidate,b['config'],b)
    ca,cb=a['config'],b['config']
    compound=ca['generation']!=cb['generation']
    if ca['seed']!=cb['seed']:
        raise ValueError('随机种子不一致')
    if compound and (ca['id']!='baseline' or cb['id'] not in ['sample1','vote2','vote5']):
        raise ValueError('不是预定的解码改变对比')
    if not compound and ca['prompt']!=cb['prompt'] and ca['calls']!=cb['calls']:
        raise ValueError('提示和调用数同时改变，不能作为单因素对照')
    left={(x['subject'],x['id']):x for x in read_csv(base/'重评分逐题结果.csv')}
    right=read_csv(candidate/'重评分逐题结果.csv')
    output=dict(基线目录=str(base),改进目录=str(candidate),基线=sa,改进=sb,
        比较性质='采样与额外计算的复合改变' if compound else '预定配置对比',
        改对=sum(left[(x['subject'],x['id'])]['答对']=='0' and x['答对']=='1' for x in right),
        改错=sum(left[(x['subject'],x['id'])]['答对']=='1' and x['答对']=='0' for x in right))
    dump(candidate/'与基线对照.json',output)
    print(json.dumps(output,ensure_ascii=False,indent=2))


def derive_pool(source):
    """Evaluate nested call budgets from the same actual five-draw pool."""
    meta=json.loads((source/'实验参数.json').read_text(encoding='utf-8'))
    if meta['config']['id']!='vote5':
        raise ValueError('只接受实际vote5生成池')
    summarize(source,meta['config'],meta)
    calls=read_csv(source/'calls.csv')
    for name,n in [('sample1',1),('vote2',2)]:
        dest=source.parent/(name+'_sharedpool_'+source.name)
        if dest.exists():raise FileExistsError(str(dest))
        dest.mkdir()
        cfg=config(name)
        child=dict(meta)
        child.update(config=cfg,config_sha256=sha(HERE/'configs'/(name+'.json')),
            provenance=dict(kind='同一真实五次采样池的嵌套预算离线评估',source=str(source),
                source_calls_sha256=sha(source/'calls.csv'),retained_calls_per_question=n,
                解释='保留每题前N次原始生成；不是独立重跑N次配置。耗时为保留调用实测时间之和；实际采集成本为五次池全部成本。'))
        dump(dest/'实验参数.json',child)
        write_csv(dest/'calls.csv',[x for x in calls if int(x['调用序号'])<=n])
        stats=summarize(dest,cfg,child)
        for original,target in [('重评分逐题结果.csv','逐题结果.csv'),('重评分各科成绩.csv','各科成绩.csv'),('重评分错误案例.csv','错误案例.csv'),('重评分汇总.json','汇总.json')]:
            (dest/target).write_bytes((dest/original).read_bytes())
        dump(dest/'运行状态.json',dict(状态='全卷共享采样池评估完成',source=str(source),独立模型重跑=False))
        print(name,json.dumps(stats,ensure_ascii=False))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['dry-run','audit-existing','download-model','run','rescore','compare','derive-pool'])
    parser.add_argument('--config',choices=['baseline','strict','role','sample1','vote2','vote5','reproduce_fewshot1'])
    parser.add_argument('--operator')
    parser.add_argument('--run-dir',type=Path)
    parser.add_argument('--baseline',type=Path)
    parser.add_argument('--candidate',type=Path)
    args=parser.parse_args()
    if args.action=='dry-run':dry_run()
    elif args.action=='audit-existing':audit_existing()
    elif args.action=='download-model':
        from huggingface_hub import snapshot_download
        snapshot_download(MODEL,revision=REVISION,local_dir=str(MODEL_DIR),allow_patterns=['config.json','generation_config.json','model.safetensors','tokenizer.json','tokenizer_config.json','merges.txt','vocab.json'])
        model_hashes();print('模型文件校验通过')
    elif args.action=='run':
        if not args.config or not args.operator:parser.error('run需要--config和--operator')
        run(args.config,args.operator)
    elif args.action=='rescore':
        if not args.run_dir:parser.error('rescore需要--run-dir')
        meta=json.loads((args.run_dir/'实验参数.json').read_text(encoding='utf-8'))
        print(json.dumps(summarize(args.run_dir,meta['config'],meta),ensure_ascii=False,indent=2))
    elif args.action=='compare':
        if not args.baseline or not args.candidate:parser.error('compare需要--baseline和--candidate')
        compare(args.baseline,args.candidate)
    elif args.action=='derive-pool':
        if not args.run_dir:parser.error('derive-pool需要--run-dir')
        derive_pool(args.run_dir)


if __name__=='__main__':
    main()
