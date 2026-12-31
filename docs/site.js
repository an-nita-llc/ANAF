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
  function confBar(conf,fallback){
    var pct=Math.round(conf*100);
    var tone=fallback?'t-warn':conf>=0.8?'t-ok':conf>=0.5?'t-info':'t-warn';
    var label=fallback?'below floor':'confidence';
    return "<div class='conf'><span class='conf-k'>"+label+"</span>"+
      "<span class='conf-bar'><span class='conf-fill "+tone+"' style='width:"+pct+"%'></span></span>"+
      "<span class='conf-pct'>"+pct+"%</span></div>";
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
      addMsg('ai',escH(D.answers[D.answers.length-1])+confBar(bv,true)+
        "<div class='conf-note'>honest fallback \u2014 no confident match in my knowledge base</div>",'fallback');
    }else{
      addMsg('ai',escH(D.answers[best])+confBar(bv,false));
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
  var chips=document.getElementById('chips');
  if(chips)chips.addEventListener('click',function(e){
    var t=e.target;
    while(t&&t!==chips&&!(t.className&&String(t.className).indexOf('chip')>=0))t=t.parentNode;
    if(t&&t!==chips&&t.textContent)ask(t.textContent);
  });
  var ns=document.getElementById('newSession');
  if(ns)ns.addEventListener('click',function(){
    dropTyper();
    log.innerHTML='';
    addMsg('ai',escH(D.greeting));
    if(input)input.focus();
  });
  addMsg('ai',escH(D.greeting));
  if(input)input.focus();
}
})();
