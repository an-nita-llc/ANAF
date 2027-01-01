(function(){
'use strict';
var root=document.documentElement;
var reduced=window.matchMedia&&window.matchMedia('(prefers-reduced-motion: reduce)').matches;

/* ---- theme (persisted, restored pre-paint by the head script) ---- */
function curTheme(){return root.getAttribute('data-theme')==='dark'?'dark':'light';}
var tt=document.getElementById('themeToggle');
if(tt)tt.addEventListener('click',function(){
  var next=curTheme()==='dark'?'light':'dark';
  root.setAttribute('data-theme',next);
  try{localStorage.setItem('anaf-site-theme',next);}catch(e){}
});

/* ---- mobile nav ---- */
var nav=document.querySelector('.nav');
var nt=document.getElementById('navToggle');
function closeNav(){if(nav)nav.classList.remove('nav-open');if(nt)nt.setAttribute('aria-expanded','false');}
if(nav&&nt)nt.addEventListener('click',function(){
  var open=nav.classList.toggle('nav-open');
  nt.setAttribute('aria-expanded',open?'true':'false');
});
var navLinks=document.getElementById('navLinks');
if(navLinks)navLinks.addEventListener('click',function(e){
  if(e.target&&e.target.tagName==='A')closeNav();
});

/* ---- onboarding deck ---- */
var ob=document.getElementById('onboard');
var slides=ob?Array.prototype.slice.call(ob.querySelectorAll('.ob-slide')):[];
var dots=ob?Array.prototype.slice.call(ob.querySelectorAll('.ob-dot')):[];
var idx=0;
function showSlide(i){
  idx=Math.max(0,Math.min(i,slides.length-1));
  slides.forEach(function(s,j){s.classList.toggle('active',j===idx);});
  dots.forEach(function(d,j){d.classList.toggle('on',j===idx);d.setAttribute('aria-current',j===idx?'true':'false');});
  var back=document.getElementById('obBack');
  var next=document.getElementById('obNext');
  if(back)back.style.visibility=idx===0?'hidden':'visible';
  if(next)next.textContent=idx===slides.length-1?'Open the chat':'Next';
}
function finishOnboard(goChat){
  if(ob)ob.setAttribute('hidden','');
  try{localStorage.setItem('anaf-site-onboarded','1');}catch(e){}
  if(goChat)window.location.href='chat.html';
}
function maybeOnboard(){
  var seen=false;
  try{seen=localStorage.getItem('anaf-site-onboarded')==='1';}catch(e){}
  if(ob&&slides.length&&!seen){ob.removeAttribute('hidden');showSlide(0);}
}
var obBack=document.getElementById('obBack');
var obNext=document.getElementById('obNext');
var obSkip=document.getElementById('obSkip');
if(obBack)obBack.addEventListener('click',function(){showSlide(idx-1);});
if(obNext)obNext.addEventListener('click',function(){
  if(idx===slides.length-1)finishOnboard(true);else showSlide(idx+1);
});
if(obSkip)obSkip.addEventListener('click',function(){finishOnboard(false);});
dots.forEach(function(d,j){d.addEventListener('click',function(){showSlide(j);});});
if(ob)ob.addEventListener('keydown',function(e){
  if(e.key==='ArrowRight'){if(idx===slides.length-1)finishOnboard(true);else showSlide(idx+1);}
  else if(e.key==='ArrowLeft')showSlide(idx-1);
  else if(e.key==='Escape')finishOnboard(false);
});
var touchX=null;
if(ob)ob.addEventListener('touchstart',function(e){touchX=e.changedTouches[0].clientX;},{passive:true});
if(ob)ob.addEventListener('touchend',function(e){
  if(touchX===null)return;
  var dx=e.changedTouches[0].clientX-touchX;touchX=null;
  if(dx<-40){if(idx===slides.length-1)finishOnboard(true);else showSlide(idx+1);}
  else if(dx>40)showSlide(idx-1);
},{passive:true});

/* ---- splash ---- */
var splash=document.getElementById('splash');
var splashGone=false;
function hideSplash(){
  if(!splash||splashGone)return;
  splashGone=true;
  splash.classList.add('hide');
  setTimeout(function(){splash.setAttribute('hidden','');maybeOnboard();},reduced?0:420);
}
var se=document.getElementById('splashEnter');
if(se)se.addEventListener('click',hideSplash);
if(splash)setTimeout(hideSplash,reduced?150:1250);
if(!splash)maybeOnboard();

/* ---- v0.12: sharded brain runtime (shared parser) ----
   * parseV5 reads a v5 brain file (magic/version/quant/topology) and
   * dequantizes f32/q8/q4 blocks in JavaScript. Pages fetch their
   * brain shards and swap the live weights client-side -- the exact
   * machinery that scales to 1M+ parameter shards. Exposed on window
   * for the AI page's playground. */
  function parseV5(buf){
    var dv=new DataView(buf);
    if(dv.getUint32(0,true)!==0x414E4146)throw new Error('bad magic');
    if(dv.getUint32(4,true)!==5)throw new Error('bad version');
    var quant=dv.getUint8(8);
    var inited=dv.getInt32(12,true);
    var actN=dv.getInt32(16,true);
    var nDims=dv.getInt32(24,true);
    var dims=[];for(var i=0;i<9;i++)dims.push(dv.getInt32(28+4*i,true));
    if(!inited||nDims<2||nDims>9)throw new Error('bad header');
    for(var d=0;d<nDims;d++)if(dims[d]<1||dims[d]>512)throw new Error('bad dims');
    var act=actN===1?'relu':actN===2?'tanh':'sigmoid';
    var off=64;
    function block(n,q){
      var out=new Array(n);
      if(q===0){for(var i=0;i<n;i++){out[i]=dv.getFloat32(off,true);off+=4;}return out;}
      var groups=Math.ceil(n/32);
      for(var g=0;g<groups;g++){
        var scale=dv.getFloat32(off,true);off+=4;
        for(var i=0;i<32&&g*32+i<n;i++){
          var qv;
          if(q===1)qv=dv.getUint8(off+i)-128;
          else{var by=dv.getUint8(off+(i>>1));qv=(i&1)?((by>>4)&15):(by&15);qv-=8;}
          out[g*32+i]=qv*scale;
        }
        off+=(q===1?32:16);
      }
      return out;
    }
    var w=[],B=[];
    for(var t=0;t<nDims-1;t++){
      var n=dims[t]*dims[t+1];
      var flat=block(n,quant),rows=dims[t],cols=dims[t+1];
      var mat=new Array(rows);
      for(var i=0;i<rows;i++){mat[i]=new Array(cols);for(var j=0;j<cols;j++)mat[i][j]=flat[i*cols+j];}
      w.push(mat);
      var bias=[];for(var j=0;j<cols;j++){bias.push(dv.getFloat32(off,true));off+=4;}
      B.push(bias);
    }
    if(nDims>=3){block(dims[1]*dims[1],quant);off+=4*dims[1];}
    var params=0;for(var t=0;t<w.length;t++)params+=dims[t]*dims[t+1]+dims[t+1];
    var qn=quant===1?'q8':quant===2?'q4':'f32';
    return {topo:dims.slice(0,nDims),act:act,w:w,b:B,params:params,quant:qn};
  }
  window.anafParseV5=parseV5;

/* ---- chat: QA over the baked brain ---- */
var D=window.ANAF_CHAT;
var log=document.getElementById('chatLog');
if(D&&log){
  function sigmoid(z){if(z<-45)return 0;if(z>45)return 1;return 1/(1+Math.exp(-z));}
  function actF(z){return D.act==='relu'?(z>0?z:0):D.act==='tanh'?Math.tanh(z):sigmoid(z);}
  function forward(x){
    var a=x;
    for(var t=0;t<D.w.length;t++){
      var z=new Array(D.topo[t+1]);
      for(var j=0;j<D.topo[t+1];j++){
        var s=D.b[t][j];
        for(var i=0;i<D.topo[t];i++)s+=a[i]*D.w[t][i][j];
        z[j]=t===D.w.length-1?sigmoid(s):actF(s);
      }
      a=z;
    }
    return a;
  }
  function qaTokenize(text){
    var low=text.toLowerCase(),ids=[],cur='';
    function flush(){if(cur){var k=D.vocab.indexOf(cur);if(k>=0&&ids.indexOf(k)<0)ids.push(k);cur='';}}
    for(var i=0;i<low.length;i++){
      var c=low.charCodeAt(i);
      if(c>=97&&c<=122)cur+=low[i];else flush();
    }
    flush();
    return ids;
  }
  function escH(s){return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');}
  function addMsg(who,html,cls){
    var d=document.createElement('div');
    d.className='msg '+who+(cls?' '+cls:'');
    d.innerHTML=html;
    log.appendChild(d);
    log.scrollTop=log.scrollHeight;
    return d;
  }
  var typer=null;
  function dropTyper(){if(typer){typer.remove();typer=null;}}
  function respond(ids){
    dropTyper();
    if(ids.length===0){addMsg('ai',escH(D.hint));return;}
    var x=new Array(D.topo[0]).fill(0);
    for(var i=0;i<ids.length;i++)x[ids[i]]=1.0;
    var y=forward(x);
    var best=0,bv=-1;
    for(var j=0;j<y.length;j++)if(y[j]>bv){bv=y[j];best=j;}
    if(bv<D.floor){
      addMsg('ai',escH(D.answers[D.answers.length-1]));
    }else{
      addMsg('ai',escH(D.answers[best]));
    }
  }
  function ask(text){
    text=text.trim();
    if(!text)return;
    addMsg('user',escH(text));
    var ids=qaTokenize(text);
    if(reduced){respond(ids);return;}
    dropTyper();
    typer=addMsg('ai',"<span class='tdot'></span><span class='tdot'></span><span class='tdot'></span>",'typing');
    setTimeout(function(){respond(ids);},420);
  }
  var input=document.getElementById('chatInput');
  var sendBtn=document.getElementById('sendBtn');
  function submit(){if(!input)return;var v=input.value;input.value='';ask(v);input.focus();}
  if(sendBtn)sendBtn.addEventListener('click',submit);
  if(input)input.addEventListener('keydown',function(e){if(e.key==='Enter'){e.preventDefault();submit();}});
  var ns=document.getElementById('newSession');
  if(ns)ns.addEventListener('click',function(){
    dropTyper();
    log.innerHTML='';
    addMsg('ai',escH(D.greeting));
    if(input)input.focus();
  });
  addMsg('ai',escH(D.greeting));
  if(input)input.focus();
  /* ---- v0.12: sharded brain runtime ----
   * If the page names a v5 brain shard, fetch it and swap the live
   * weights: the chat then runs from a real brain file fetched
   * client-side -- the exact machinery that scales to 1M+ parameter
   * shards (same format, bigger files). Any failure leaves the baked
   * brain active, so offline-first still holds. */
  if(D.shard){
    fetch(D.shard).then(function(r){
      if(!r.ok)throw new Error('shard fetch failed');
      return r.arrayBuffer();
    }).then(function(buf){
      var v=parseV5(buf);
      if(v.topo[0]!==D.topo[0]||v.topo[v.topo.length-1]!==D.topo[D.topo.length-1])throw new Error('shard topology mismatch');
      D.topo=v.topo;D.act=v.act;D.w=v.w;D.b=v.b;
      addMsg('ai',escH('Sharded brain loaded: '+D.shard+' ('+v.params+' parameters, '+v.quant+') -- the forward pass now runs from the fetched file.'));
    }).catch(function(){/* offline or missing shard: the baked brain stays active */});
  }
  /* ---- v0.12.1: the 1M-parameter iris brain, served as a shard ---- */
  var irisGo=document.getElementById('irisGo');
  if(irisGo){
    var irisLabels=['setosa','versicolor','virginica'];
    function isigmoid(z){if(z<-45)return 0;if(z>45)return 1;return 1/(1+Math.exp(-z));}
    var irisBrain=null;
    fetch('anaf_iris.w5').then(function(r){
      if(!r.ok)throw new Error('fetch failed');
      return r.arrayBuffer();
    }).then(function(buf){
      irisBrain=parseV5(buf);
      document.getElementById('irisStatus').textContent='shard loaded: '+irisBrain.params+' parameters ('+irisBrain.quant+')';
    }).catch(function(){
      document.getElementById('irisStatus').textContent='anaf_iris.w5 not found -- run africa/models/bench/scale_1m.anaf to regenerate it';
    });
    irisGo.addEventListener('click',function(){
      var x=[];
      for(var i=0;i<4;i++){
        var v=parseFloat(document.getElementById('iris'+i).value);
        if(!isFinite(v)){document.getElementById('irisResult').innerHTML='<span class=\'err\'>Enter all four measurements.</span>';return;}
        x.push(v);
      }
      if(!irisBrain){document.getElementById('irisResult').innerHTML='<span class=\'err\'>Brain shard not loaded yet.</span>';return;}
      var a=x;
      for(var t=0;t<irisBrain.w.length;t++){
        var z=new Array(irisBrain.topo[t+1]);
        for(var j=0;j<irisBrain.topo[t+1];j++){
          var s=irisBrain.b[t][j];
          for(var i=0;i<irisBrain.topo[t];i++)s+=a[i]*irisBrain.w[t][i][j];
          z[j]=isigmoid(s);
        }
        a=z;
      }
      var best=0;for(var j=1;j<a.length;j++)if(a[j]>a[best])best=j;
      var html='<strong>'+irisLabels[best]+'</strong>';
      for(var j=0;j<a.length;j++){
        var pct=(a[j]*100).toFixed(1);
        html+="<div class='irow'><span class='ilab'>"+irisLabels[j]+"</span><div class='bar'><div class='fill' style='width:"+pct+"%'></div></div><span class='conf-pct'>"+pct+"%</span></div>";
      }
      document.getElementById('irisResult').innerHTML=html;
    });
  }
}
})();
