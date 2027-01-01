'use strict';
const $ = id => document.getElementById(id);
const aliases = {
  date:['timestamp','transactiondate','transactiontime','datetime','date','txndate','txndatetime','transactiondatetime','valuedate','postedat','createdat'],
  from:['sourceaccount','srcaccountid','source','sender','from','payer','payerupiid','senderid','fromaccount'],
  to:['destinationaccount','dstaccountid','destination','receiver','recipient','to','payee','payeeupiid','receiverid','toaccount'],
  amount:['amount','transactionamount','txnamount','amountinr','value'],
  debit:['debit','debitamount','withdrawal','withdrawalamt','withdrawalamount','debitinr'],
  credit:['credit','creditamount','deposit','depositamt','depositamount','creditinr'],
  party:['counterparty','counterpartyid','vpa','upiid','partyid'],
  ref:['transactionid','txnid','reference','referenceno','utr','utrnumber','ref','refno','upitransactionid','chqrefno','transactionreference'],
  currency:['currency','currencycode','ccy']
};
const labels={date:'Date / timestamp',from:'Sender ID',to:'Recipient ID',amount:'Amount',debit:'Debit',credit:'Credit',party:'Counterparty ID (optional)',ref:'Unique reference (optional)',currency:'Currency column (optional)'};
let session = [], pending = [], headers = [], fileName = '', files = [], settings, page = 0, revision = 0;
const norm = s => s.toLowerCase().replace(/[^a-z0-9]/g,'');
function fail(message){throw new Error(message)}
function message(text=''){$('message').textContent=text;if(text) $('message').scrollIntoView({block:'nearest'})}
function download(name,content,type){
  const link=document.createElement('a');
  link.href=URL.createObjectURL(new Blob([content],{type}));
  link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(link.href),5000);
}
$('template').onclick=()=>download('transactions.csv','transaction_id,timestamp,source_account,destination_account,amount,currency\r\n','text/csv');
function parseCSV(text){
  const rows=[];let row=[],cell='',quoted=false,closed=false;
  for(let i=0;i<=text.length;i++){
    const c=i===text.length?'\n':text[i];
    if(quoted){
      if(c==='"'){
        if(text[i+1]==='"'){cell+='"';i++}else{quoted=false;closed=true}
      }else cell+=c;
    }else if(c===','||c==='\n'||c==='\r'){
      row.push(cell.trim());cell='';closed=false;
      if(row.length>120)fail('Limit the export to 120 columns.');
      if(c!==','){
        if(row.some(Boolean))rows.push(row);
        if(rows.length>25001)fail('Split the file into batches of up to 25,000 rows.');
        row=[];
        if(c==='\r'&&text[i+1]==='\n')i++;
      }
    }else if(c==='"'&&!cell&&!closed)quoted=true;
    else if(closed||c==='"')fail('Check CSV quotation marks near record '+(rows.length+1)+'.');
    else cell+=c;
  }
  if(quoted||rows.length<2)fail('Provide one header row and at least one complete payment.');
  if(rows[0].some(h=>!h)||new Set(rows[0].map(h=>h.toLowerCase())).size!==rows[0].length)fail('Each column needs a unique, non-empty name.');
  const mismatch=rows.findIndex(row=>row.length!==rows[0].length);
  if(mismatch>=0)fail('Record '+(mismatch+1)+' has a different number of columns. Quote amounts containing commas.');
  return rows;
}
function guess(key){return headers.findIndex(h=>aliases[key].includes(norm(h)))}
function mapFields(){
  $('columns').replaceChildren();
  const keys=$('kind').value==='ledger'?['date','from','to','amount']:['date','debit','credit','party'];
  for(const key of [...keys,'ref','currency']){
    const label=document.createElement('label'),select=document.createElement('select');
    label.textContent=labels[key];select.id='col-'+key;
    select.add(new Option('Choose column',''));
    headers.forEach((h,i)=>select.add(new Option(h,String(i))));
    select.selectedIndex=guess(key)+1;
    label.append(select);$('columns').append(label);
  }
}
$('kind').onchange=mapFields;
let fileVersion=0;
async function choose(file){
  if(!file)return;
  const version=++fileVersion;
  $('mapping').hidden=true;pending=[];message();$('file-name').textContent='Choose a CSV';
  try{
    if(!/\.csv$/i.test(file.name)||file.size>5000000)fail('Choose a CSV file of at most 5 MB.');
    const data=await file.arrayBuffer();if(version!==fileVersion)return;
    [headers,...pending]=parseCSV(new TextDecoder('utf-8',{fatal:true}).decode(data));
    if(session.length+pending.length>25000)fail('The combined session would exceed 25,000 transactions.');
    fileName=file.name;
    $('file-name').textContent=fileName+' · '+pending.length.toLocaleString()+' records';
    $('kind').value=settings?.kind||(guess('debit')>=0&&guess('credit')>=0?'statement':'ledger');
    const cur=guess('currency');
    if(!settings&&cur>=0&&['INR','USD','EUR','GBP','AED'].includes(pending[0][cur].toUpperCase()))$('currency').value=pending[0][cur].toUpperCase();
    for(const key of ['currency','kind'])$(key).disabled=!!settings;
    mapFields();$('mapping').hidden=false;
  }catch(err){message(err.message)}
}
$('browse').onclick=()=>$('file').click();
$('file').onchange=e=>{choose(e.target.files[0]);e.target.value=''};
$('drop').ondragover=e=>{e.preventDefault();$('drop').classList.add('over')};
$('drop').ondragleave=()=>$('drop').classList.remove('over');
$('drop').ondrop=e=>{e.preventDefault();$('drop').classList.remove('over');choose(e.dataTransfer.files[0])};
function dateValue(input){
  const m=input.match(/^(\d{1,4})[-/](\d{1,2})[-/](\d{1,4})(?:[ T](\d{1,2}):(\d\d)(?::(\d\d)(\.\d{1,6})?)?\s*(Z|[+-]\d\d:?\d\d)?)?$/i);
  if(!m)fail('Use YYYY-MM-DD or a numeric date with a four-digit year. Use 24-hour times.');
  let [y,mo,d]=m.slice(1,4).map(Number);
  if(m[1].length!==4){
    if(m[3].length!==4)fail('The year must have four digits.');
    [y,mo,d]=$('order').value==='day'?[d,mo,y]:[d,y,mo];
  }
  const check=new Date(Date.UTC(y,mo-1,d));
  if(y<1900||check.getUTCFullYear()!==y||check.getUTCMonth()+1!==mo||check.getUTCDate()!==d||Number(m[4])>23)fail('Invalid calendar date or time.');
  const stamp=check.toISOString().slice(0,10);
  const ms=Date.parse(stamp+'T'+(m[4]||'00').padStart(2,'0')+':'+(m[5]||'00')+':'+(m[6]||'00')+(m[7]||'')+(m[8]||$('zone').value));
  if(!Number.isFinite(ms))fail('Invalid date or time.');
  return {ms,timed:!!m[4],day:stamp};
}
function minor(s,currency){
  if(!s||s==='-')return 0;
  const symbol={INR:'₹',USD:'$',EUR:'€',GBP:'£'}[currency];
  if(symbol&&s.startsWith(symbol))s=s.slice(1).trim();
  if(!/^(?:\d+|\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3})(?:\.\d{1,2})?$/.test(s))fail('Expected a positive amount in '+currency+' with up to two decimals.');
  const [whole,part='']=s.replaceAll(',','').split('.');
  const n=Number(whole)*100+Number(part.padEnd(2,'0'));
  if(!Number.isSafeInteger(n))fail('Amount is too large.');
  return n;
}
function normalize(){
  const indices={};
  for(const field of $('columns').querySelectorAll('select')){
    const key=field.id.slice(4);
    if(field.value!=='')indices[key]=Number(field.value);
    else if(!['ref','party','currency'].includes(key))fail('Select '+labels[key]+'.');
  }
  if(new Set(Object.values(indices)).size!==Object.keys(indices).length)fail('Use a different column for each field.');
  const statement=$('kind').value==='statement',currency=$('currency').value;
  const ids=new Set(session.map(t=>t.ref));
  if(session.length&&(!indices.hasOwnProperty('ref')||ids.has('')))fail('To combine files, each payment in both files needs a unique reference.');
  let total=session.reduce((a,t)=>a+t.amount,0);
  return pending.map((row,i)=>{
    try{
      const get=k=>row[indices[k]]||'';
      if('currency' in indices&&get('currency').toUpperCase()!==currency)fail('Mixed or missing currency. Import one currency at a time.');
      const date=dateValue(get('date')),ref=get('ref');
      if('ref' in indices&&(!ref||ids.has(ref)))fail('Missing or repeated transaction reference. No changes were made.');
      ids.add(ref);
      let from=get('from'),to=get('to'),amount;
      if(statement){
        const debit=minor(get('debit'),currency),credit=minor(get('credit'),currency);
        if(!!debit===!!credit)fail('Exactly one debit or credit must be positive.');
        amount=debit||credit;
        const party=get('party')||null;
        if(party==='My account')fail('Use a unique counterparty identifier.');
        from=debit?'My account':party;to=credit?'My account':party;
      }else{
        amount=minor(get('amount'),currency);
        if(!from||!to||!amount)fail('Provide both accounts and a positive amount.');
      }
      if([from,to,ref].some(x=>x&&x.length>160))fail('Use identifiers of 160 characters or fewer.');
      total+=amount;if(!Number.isSafeInteger(total))fail('Combined amount is too large.');
      return {...date,from,to,amount,ref,decision:'Open'};
    }catch(e){fail('Record '+(i+2)+' · '+e.message)}
  });
}

function evaluate(list){
  const senders=new Map(),recipients=new Map(),pairs=new Map();
  function group(map,id){if(!map.has(id))map.set(id,{events:[],left:0,fast:0,counts:new Map(),amounts:[]});return map.get(id)}
  function add(bucket,t,id){
    const {events,counts}=bucket;
    events.push({ms:t.ms,id});
    if(id)counts.set(id,(counts.get(id)||0)+1);
    while(events[bucket.left].ms<t.ms-3600000){
      const old=events[bucket.left++].id;
      if(old){const n=counts.get(old)-1;if(n)counts.set(old,n);else counts.delete(old)}
    }
    while(events[bucket.fast].ms<t.ms-600000)bucket.fast++;
  }
  const amounts=list.map(t=>t.amount).sort((a,b)=>a-b);
  const typical=amounts[Math.floor(amounts.length/2)]||1;
  for(const t of list){
    const evidence=t.evidence=[];
    delete t.score;
    const sender=t.from&&group(senders,t.from);
    const receiver=t.to&&group(recipients,t.to);
    let gap=0,count=0,links=0;
    if(sender){
      const a=sender.amounts,n=a.length,middle=Math.floor(n/2);
      const median=n%2?a[middle]:(a[middle-1]+a[middle])/2;
      if(n>=10&&t.amount>=5*median)evidence.push((t.amount/median).toFixed(1)+'× prior sender median');
      let l=0,r=n;while(l<r){const m=(l+r)>>1;if(a[m]<t.amount)l=m+1;else r=m}a.splice(l,0,t.amount);
      if(t.timed){
        if(sender.events.length)gap=Math.min(1e9,(t.ms-sender.events.at(-1).ms)/1000);
        add(sender,t,t.to);
        count=sender.events.length-sender.fast;links=sender.counts.size;
        if(count>=5)evidence.push(count+' outgoing in 10 min');
        if(links>=5)evidence.push(links+' recipients in 1 hour');
      }
    }
    if(t.timed&&receiver&&settings.kind!=='merchant'){
      add(receiver,t,t.from);
      if(receiver.counts.size>=5)evidence.push(receiver.counts.size+' senders in 1 hour');
    }
    if(t.timed&&t.from&&t.to){
      const key=JSON.stringify([t.from,t.to,t.amount]);
      const reverse=JSON.stringify([t.to,t.from,t.amount]);
      if(t.ms-pairs.get(key)<=600000)evidence.push('Same pair and amount within 10 min');
      if(t.from!==t.to&&t.ms-pairs.get(reverse)<=3600000)evidence.push('Same amount returned within 1 hour');
      pairs.set(key,t.ms);
    }
    t.features=[Math.min(1e9,t.amount/typical),gap,count,links];
  }
}
const money=n=>new Intl.NumberFormat('en-IN',{style:'currency',currency:settings.currency}).format(n/100);
const displayTime=t=>t.timed?new Date(t.ms).toISOString().slice(0,19).replace('T',' '):t.day+' (date only)';
const sum=(items,key='amount')=>items.reduce((n,t)=>n+(t[key]||0),0);
function options(id,label,key){
  $(id).replaceChildren(new Option(label,''));
  for(const value of new Set(session.map(t=>t[key])))$(id).add(new Option(value,value));
}
function present(list,info){
  settings=info;revision++;page=0;
  session=list.sort((a,b)=>a.ms-b.ms);
  evaluate(session);
  const merchant=info.kind==='merchant',statement=info.kind==='statement';
  $('gateway').hidden=$('setup').hidden=true;
  $('results').hidden=$('clear').hidden=false;
  $('token').value='';
  $('refresh').hidden=!merchant;$('append').hidden=merchant;$('method').hidden=$('status').hidden=!merchant;
  if(merchant){
    options('method','All methods','method');options('status','All statuses','status');
    $('summary').textContent='Gross captured includes refunded payments. Net excludes recorded refunds, before fees. Failed and pending attempts are included in behavior checks. '+info.non_inr+' non-INR records excluded.';
  }else $('summary').textContent='';
  $('count').textContent=session.length.toLocaleString();
  $('out-label').textContent=merchant?'Gross captured':statement?'Debits':'Total transferred';
  $('in-label').textContent=merchant?'Net after refunds':statement?'Credits':'Accounts';
  const captured=session.filter(t=>['captured','refunded'].includes(t.status));
  $('out').textContent=money(merchant?sum(captured):statement?sum(session.filter(t=>t.from==='My account')):sum(session));
  $('incoming').textContent=merchant?money(sum(captured)-sum(captured,'refunded')):statement?money(sum(session.filter(t=>t.to==='My account'))):new Set(session.flatMap(t=>[t.from,t.to])).size;
  const flagged=session.filter(t=>t.evidence.length).length;
  $('flags').textContent=flagged;
  $('filter').value=flagged?'flagged':'all';$('search').value='';
  $('source').textContent=merchant?'Razorpay · '+(info.mode==='live'?'LIVE':'TEST — simulated')+' · '+info.hours+'h snapshot · fetched '+new Date(info.retrieved).toLocaleString():files.join(' + ')+' · imported '+new Date().toLocaleString();
  const missing=session.filter(t=>!t.from||!t.to).length,untimed=session.filter(t=>!t.timed).length;
  $('coverage').textContent=session.length?displayTime(session[0])+' to '+displayTime(session.at(-1))+' · '+missing+' missing counterparties · '+untimed+' date only.'+(merchant?' Payer labels are temporary, based on available customer, UPI or card identifiers. Merchant fan-in excluded.':''):'No INR payments in this window.';
  $('model-result').textContent=session.length<20?'At least 20 records are needed.':'';
  $('model').disabled=session.length<20;
  $('mapping').hidden=true;pending=[];headers=[];message();render();window.scrollTo(0,0);
}
function render(){
  const q=$('search').value.trim().toLowerCase(),filter=$('filter').value;
  const rows=session.filter(t=>(
    (filter==='all'||filter==='flagged'&&t.evidence.length||filter==='open'&&t.evidence.length&&t.decision==='Open'||filter==='reviewed'&&t.decision!=='Open')&&
    (settings.kind!=='merchant'||(!$('status').value||t.status===$('status').value)&&(!$('method').value||t.method===$('method').value))&&
    [t.from,t.to,t.ref].some(s=>String(s||'').toLowerCase().includes(q))
  )).sort((a,b)=>((b.score||0)-(a.score||0))||b.evidence.length-a.evidence.length||b.ms-a.ms);
  page=Math.min(page,Math.max(0,Math.ceil(rows.length/40)-1));
  $('rows').replaceChildren();
  const start=page*40;
  for(const t of rows.slice(start,start+40)){
    const tr=$('rows').insertRow(),select=document.createElement('select');
    for(const name of ['Open','Reviewed','Escalate'])select.add(new Option(name,name));
    select.value=t.decision;select.setAttribute('aria-label','Decision for '+(t.ref||displayTime(t)));
    select.onchange=()=>{t.decision=select.value;render()};
    tr.insertCell().append(select);
    for(const value of [displayTime(t),t.from||'Unknown',t.to||'Unknown',money(t.amount),t.ref||'—',t.method?t.method+' · '+t.status+(t.refunded?' · returned '+money(t.refunded):''):'Imported'])tr.insertCell().textContent=value;
    const last=tr.insertCell();last.className=t.evidence.length?'flag':'';
    last.textContent=(t.evidence.join(' · ')||'No rule triggered')+(t.score!=null?' · Outlier '+t.score.toFixed(3):'');
  }
  $('range').textContent=rows.length?(start+1)+'–'+Math.min(start+40,rows.length)+' of '+rows.length:'No matching payments';
  $('prev').disabled=!page;$('next').disabled=start+40>=rows.length;
}
for(const id of ['filter','method','status','search'])$(id).oninput=()=>{page=0;render()};
$('prev').onclick=()=>{page--;render()};
$('next').onclick=()=>{page++;render()};
$('clear').onclick=()=>location.reload();
$('analyze').onclick=()=>{
  try{
    const extra=normalize();
    files.push(fileName);
    present([...session,...extra],{currency:$('currency').value,kind:$('kind').value});
  }catch(e){message(e.message)}
};
$('append').onclick=()=>{
  $('setup').hidden=false;$('mapping').hidden=true;$('file-name').textContent='Add records for the same account or ledger';
  $('cancel').hidden=false;$('setup').scrollIntoView();
};
$('cancel').onclick=()=>{
  fileVersion++;pending=[];headers=[];$('mapping').hidden=true;$('file-name').textContent='Drop a CSV file here';
  $('setup').hidden=!!session.length;message();
};
$('export').onclick=()=>download('review-'+(settings.mode||'csv')+'.json',JSON.stringify({
  source:$('source').textContent,currency:settings.currency,exported:new Date().toISOString(),
  payments:session.map(t=>({reference:t.ref,from:t.from,to:t.to,amountMinor:t.amount,time:displayTime(t),status:t.status,method:t.method,refundedMinor:t.refunded,evidence:t.evidence,outlier:t.score,decision:t.decision}))
},null,2),'application/json');
$('model').onclick=async()=>{
  const request=revision;$('model').disabled=true;$('model-result').textContent='Fitting model…';
  try{
    const r=await fetch('/api/v1/review/outliers',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({rows:session.map(t=>t.features)})});
    if(!r.ok)fail('Model unavailable. Your local checks are unchanged.');
    const {scores}=await r.json();if(request!==revision)return;
    if(scores.length!==session.length)fail('Incomplete response.');
    session.forEach((t,i)=>t.score=scores[i]);$('filter').value='all';page=0;render();
    $('model-result').textContent='Sorted by anomaly score, highest first. Rule flags are unchanged.';
  }catch(e){if(request===revision)$('model-result').textContent=e.message}
  finally{if(request===revision)$('model').disabled=false}
};

let modes={},busy=false;
function configure(){
  const mode=$('mode').value,ready=!!modes[mode];
  $('connection').textContent=ready?'Configured · awaiting sign-in':'Setup required';
  $('config').textContent=ready?' Use your private workspace token.':' Set RAZORPAY_'+mode.toUpperCase()+'_KEY_ID, RAZORPAY_'+mode.toUpperCase()+'_KEY_SECRET and FRAUDGRAPH_'+mode.toUpperCase()+'_TOKEN on the server.';
  $('sync').disabled=!ready||busy;$('token').disabled=!ready||busy;
  $('mode').disabled=$('period').disabled=busy||settings?.kind==='merchant';
  $('browse').disabled=$('analyze').disabled=$('refresh').disabled=busy;
}
$('refresh').onclick=()=>{
  $('gateway').hidden=false;
  $('config').textContent=' Re-enter your workspace token. A refresh replaces the rolling window. Export decisions first to keep records that age out.';
  $('sync').textContent='Refresh snapshot';
  $('token').focus();
};
$('mode').onchange=()=>{$('token').value='';message();configure()};
fetch('/api/v1/sources',{cache:'no-store'}).then(r=>r.json()).then(data=>{modes=data;configure()}).catch(()=>{$('connection').textContent='Source status unavailable'});
$('sync').onclick=async()=>{
  const token=$('token').value.trim(),mode=$('mode').value,hours=$('period').value;
  if(!token)return message('Enter your FraudGraph access token. Never enter a Razorpay API secret.');
  $('token').value='';busy=true;fileVersion++;configure();message('Retrieving payments…');
  try{
    const r=await fetch('/api/v1/merchant/'+mode+'?hours='+hours,{cache:'no-store',headers:{Authorization:'Bearer '+token}});
    const data=await r.json();
    if(!r.ok)fail(data.detail||'Payment retrieval failed.');
    if(mode!==data.mode)fail('Environment mismatch.');
    const prior=new Map(session.map(t=>[t.ref,t]));
    const records=data.payments.map(t=>{
      const old=prior.get(t.ref);
      const unchanged=old&&old.amount===t.amount&&old.refunded===t.refunded&&old.status===t.status;
      return {...t,timed:true,decision:unchanged?old.decision:'Open'};
    });
    present(records,{...data,kind:'merchant',hours,currency:'INR'});
  }catch(e){message(e.message)}
  finally{busy=false;configure()}
};
window.addEventListener('pageshow',e=>{if(e.persisted)location.reload();$('token').value=''});
