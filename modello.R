cols <- c("game_id","season","season_type","game_date","athlete_id","athlete_display_name","team_id","team_abbreviation",
  "opponent_team_abbreviation","home_away","minutes","points","rebounds","assists","field_goals_attempted","free_throws_attempted","starter",
  "three_point_field_goals_made","three_point_field_goals_attempted")
T0 <- do.call(rbind, lapply(2023:2027, function(y) read.csv(sprintf("dati/player_box_%d.csv",y))[,cols]))
T0 <- T0[which(T0$season_type==2 & T0$minutes>0 & !is.na(T0$points)),]
sq <- names(which(table(T0$opponent_team_abbreviation)>1000))
T0 <- T0[T0$opponent_team_abbreviation %in% sq & T0$team_abbreviation %in% sq,]
T0$game_date <- as.Date(T0$game_date); T0[is.na(T0)] <- 0
T0$tit0 <- as.numeric(T0$starter %in% c(TRUE,"True","TRUE","true"))
cat("squadre",length(sq),"righe",nrow(T0),"ultima",format(max(T0$game_date)),"\n")
prima <- function(x,k){s<-c(0,cumsum(x));i<-seq_along(x);s[i]-s[pmax(i-k,1)]}
T0 <- T0[order(T0$athlete_id,T0$season,T0$game_date),]
g <- paste(T0$athlete_id,T0$season); num <- ave(T0$points,g,FUN=seq_along)-1; G <- g
pm <- function(v,k) ave(v,G,FUN=function(x) prima(x,k))
med <- function(v,k) pm(v,k)/pmax(pmin(num,k),1)
T0$minuti5 <- med(T0$minutes,5); T0$min20 <- med(T0$minutes,20); T0$tit <- med(T0$tit0,5)
T0$min1 <- ave(T0$minutes,g,FUN=function(v) c(v[1],head(v,-1)))
T0$fga_min <- pm(T0$field_goals_attempted,15)/pmax(pm(T0$minutes,15),1); T0$fta_min <- pm(T0$free_throws_attempted,15)/pmax(pm(T0$minutes,15),1)
T0$tiri <- T0$minuti5*T0$fga_min
riposo <- ave(as.numeric(T0$game_date),g,FUN=function(d) c(5,diff(d))); T0$b2b <- as.numeric(riposo==1)
ST <- c("points","rebounds","assists")
for (s in ST) {
  T0[[paste0(s,"_m10")]] <- med(T0[[s]],10)
  T0[[paste0(s,"_stima")]] <- T0$minuti5*pm(T0[[s]],30)/pmax(pm(T0$minutes,30),1)
}
# concessi dall'avversario
av <- aggregate(cbind(points,rebounds,assists) ~ season+opponent_team_abbreviation+game_id+game_date, data=T0, FUN=sum)
av <- av[order(av$opponent_team_abbreviation,av$season,av$game_date),]; h <- paste(av$opponent_team_abbreviation,av$season)
na <- ave(av$points,h,FUN=seq_along)-1
j <- match(paste(T0$game_id,T0$opponent_team_abbreviation), paste(av$game_id,av$opponent_team_abbreviation))
for (s in ST) { v <- ave(av[[s]],h,FUN=function(x) prima(x,15))/pmin(na,15); T0[[paste0(s,"_avv")]] <- v[j] }
# compagni assenti
for (v in c("ass_min",paste0("ass_",ST))) T0[[v]] <- 0
for (q in split(seq_len(nrow(T0)), paste(T0$team_id,T0$season))) {
  d <- T0[q,]; gm <- unique(d$game_id[order(d$game_date)])
  for (i in seq_along(gm)[-(1:5)]) {
    rec <- d[d$game_id %in% gm[max(1,i-10):(i-1)],]; idx <- q[d$game_id==gm[i]]
    miss <- rec[!rec$athlete_id %in% T0$athlete_id[idx],]; if (!nrow(miss)) next
    mm <- tapply(miss$minutes,miss$athlete_id,mean); k <- mm>=15
    T0$ass_min[idx] <- sum(mm[k])
    for (s in ST) T0[[paste0("ass_",s)]][idx] <- sum(tapply(miss[[s]],miss$athlete_id,mean)[k])
  }
}
x <- T0[num>=10 & !is.na(T0$points_avv),]
mf <- minutes ~ minuti5+min1+min20+tit+ass_min+b2b
mm <- lm(mf, data=x[x$season<=2025,]); x$min_prev <- pmin(pmax(predict(mm,x),3),42)
for (an in 2026:2027) { te<-x[x$season==an,]; cat("minuti",an,round(mean(abs(te$minutes-te$minuti5)),3),"->",round(mean(abs(te$minutes-te$min_prev)),3),"\n") }
forma <- function(s,extra) reformulate(c(sprintf("log(%s_stima+1)",s),sprintf("log(%s_m10+1)",s),"minuti5",paste0(s,"_avv"),"home_away",extra), s)
rapporto <- function(d,mu,th,s) { q <- ((d[[s]]-mu)^2-mu)/(mu^2/th); o <- order(d$athlete_id,d$game_date); a <- d$athlete_id[o]
  n <- ave(q[o],a,FUN=seq_along)-1; somma <- ave(q[o],a,FUN=cumsum)
  list(prima=pmin(pmax((somma-q[o]+30)/(n+30),.4),2.5)[order(o)], dopo=setNames(pmin(pmax((tapply(q[o],a,sum)+30)/(table(a)+30),.4),2.5), names(tapply(q[o],a,sum)))) }
soglie <- list(points=c(10,15,20,25),rebounds=c(4,6,8,10),assists=c(2,4,6,8))
# --- triple segnate ---
T0$threes <- T0$three_point_field_goals_made; T0$tpa <- T0$three_point_field_goals_attempted
T0$threes_m10 <- med(T0$threes,10); T0$tpa_stima <- T0$minuti5*pm(T0$tpa,30)/pmax(pm(T0$minutes,30),1)
T0$pct3s <- (pm(T0$threes,80)+.36*60)/(pm(T0$tpa,80)+60)
av3 <- aggregate(cbind(threes,tpa) ~ season+opponent_team_abbreviation+game_id+game_date, data=T0, FUN=sum)
av3 <- av3[order(av3$opponent_team_abbreviation,av3$season,av3$game_date),]; h3 <- paste(av3$opponent_team_abbreviation,av3$season)
n3 <- ave(av3$tpa,h3,FUN=seq_along)-1; j3 <- match(paste(T0$game_id,T0$opponent_team_abbreviation), paste(av3$game_id,av3$opponent_team_abbreviation))
for (s in c("threes","tpa")) T0[[paste0(s,"_avv")]] <- (ave(av3[[s]],h3,FUN=function(v) prima(v,15))/pmin(n3,15))[j3]
x3 <- T0[num>=10 & !is.na(T0$points_avv) & !is.na(T0$tpa_avv),]; x3$min_prev <- pmin(pmax(predict(mm,x3),3),42)
m3 <- glm(threes~log(tpa_stima+1)+log(threes_m10+1)+log(pct3s)+minuti5+home_away+log(min_prev)+ass_min+threes_avv+tpa_avv, family=quasipoisson, data=x3)
mu3 <- fitted(m3); th3 <- sum(mu3^2)/sum((x3$threes-mu3)^2-mu3)
out <- list()
for (s in ST) {
  new <- c("ass_min",paste0("ass_",s),"log(min_prev)", if (s=="points") c("log(tiri+1)","fta_min"))
  tr <- x[x$season<=2025,]
  res <- lapply(list(vecchio=NULL,nuovo=new), function(e) glm(forma(s,e),family=quasipoisson,data=tr))
  P <- lapply(res, function(m) predict(m,x,type="response"))
  th <- lapply(P, function(mu){ i<-x$season<=2025; sum(mu[i]^2)/sum((x[[s]][i]-mu[i])^2-mu[i]) })
  r <- rapporto(x,P$nuovo,th$nuovo,s)$prima
  ll <- function(i,mu,size) mean(sapply(soglie[[s]],function(k){p<-pmin(pmax(1-pnbinom(k-1,mu=mu[i],size=size[i]),1e-6),1-1e-6);y<-x[[s]][i]>=k;-mean(y*log(p)+(1-y)*log(1-p))}))
  mae <- list()
  for (an in 2026:2027) { i <- x$season==an
    mae[[as.character(an)]] <- c(media10=mean(abs(x[[s]][i]-x[[paste0(s,"_m10")]][i])), vecchio=mean(abs(x[[s]][i]-P$vecchio[i])), nuovo=mean(abs(x[[s]][i]-P$nuovo[i])))
    cat(s,an,"MAE",round(mae[[as.character(an)]],3)," logloss",round(ll(i,P$vecchio,rep(th$vecchio,nrow(x))),5),"->",round(ll(i,P$nuovo,th$nuovo/r),5),"\n") }
  # calibrazione sul 2025-26
  i <- x$season==2026
  cal <- do.call(rbind,lapply(soglie[[s]],function(k) data.frame(p=1-pnbinom(k-1,mu=P$nuovo[i],size=(th$nuovo/r)[i]), y=x[[s]][i]>=k)))
  b <- cut(cal$p,seq(0,1,.1)); tab <- data.frame(prevista=tapply(cal$p,b,mean), osservata=tapply(cal$y,b,mean), casi=as.vector(table(b))); print(round(tab,3))
  # modello finale su tutti i dati
  fin <- glm(forma(s,new),family=quasipoisson,data=x); mu <- fitted(fin); tf <- sum(mu^2)/sum((x[[s]]-mu)^2-mu)
  out[[s]] <- list(coef=as.list(coef(fin)), theta=tf, rap=as.list(rapporto(x,mu,tf,s)$dopo), mae=unname(mae[["2026"]]))
}
mfin <- lm(mf,data=x)
# stato attuale di giocatori e squadre
ora <- T0[T0$season==2027,]; ora <- ora[order(ora$game_date),]
tdate <- split(ora$game_date, ora$team_abbreviation)
pl <- lapply(split(ora,ora$athlete_id), function(d) {
  n <- nrow(d); u <- function(v,k) mean(tail(v,k)); sq <- d$team_abbreviation[n]
  dg <- unique(ora$game_id[ora$team_abbreviation==sq]); recenti <- sum(d$game_id %in% tail(dg,10) & d$team_abbreviation==sq)
  if (n<10 && recenti==0) return(NULL)
  o <- list(id=as.character(d$athlete_id[n]), n=d$athlete_display_name[n], sq=sq, last=format(max(d$game_date)), ok=n>=10, rec=recenti>0,
    min5=u(d$minutes,5), min1=d$minutes[n], min20=u(d$minutes,20), tit=u(d$tit0,5),
    fga=sum(tail(d$field_goals_attempted,15))/sum(tail(d$minutes,15)), fta=sum(tail(d$free_throws_attempted,15))/sum(tail(d$minutes,15)))
  r10 <- d[d$game_id %in% tail(dg,10) & d$team_abbreviation==sq,]
  o$amin <- if (nrow(r10)) mean(r10$minutes) else 0
  for (s in ST) { o[[s]] <- list(m10=u(d[[s]],10), stima=u(d$minutes,5)*sum(tail(d[[s]],30))/sum(tail(d$minutes,30)), ass=if (nrow(r10)) mean(r10[[s]]) else 0,
      rap=if (is.null(out[[s]]$rap[[o$id]])) 1 else out[[s]]$rap[[o$id]]) }
  o$threes <- list(m10=u(d$threes,10), tpa=u(d$minutes,5)*sum(tail(d$tpa,30))/sum(tail(d$minutes,30)), pct=(sum(tail(d$threes,80))+.36*60)/(sum(tail(d$tpa,80))+60), ass=if (nrow(r10)) mean(r10$threes) else 0)
  o })
for (s in ST) out[[s]]$rap <- NULL
out$threes <- list(coef=as.list(coef(m3)), theta=th3)
av27 <- av[av$season==2027,]
teams <- lapply(split(av27,av27$opponent_team_abbreviation), function(d){d<-d[order(d$game_date),]; lapply(setNames(ST,ST), function(s) mean(tail(d[[s]],15)))})
a3 <- av3[av3$season==2027,]
for (t in names(teams)) { d <- a3[a3$opponent_team_abbreviation==t,]; d <- d[order(d$game_date),]; teams[[t]]$threes <- mean(tail(d$threes,15)); teams[[t]]$tpa <- mean(tail(d$tpa,15)) }
jsonlite::write_json(list(data=format(max(ora$game_date)), minuti=as.list(coef(mfin)), mod=out, teams=teams, players=unname(Filter(Negate(is.null),pl))), "beta.json", auto_unbox=TRUE, digits=7)

# --- modello squadre ---
G <- aggregate(points ~ season+game_id+game_date+team_abbreviation+opponent_team_abbreviation+home_away, data=T0, FUN=sum)
A <- unique(T0[,c("game_id","team_abbreviation","ass_min","ass_points")])
G <- merge(G,A,by=c("game_id","team_abbreviation"))
H <- G[G$home_away=="home",]; W <- G[G$home_away=="away",]
M <- merge(H,W[,c("game_id","points","ass_points")],by="game_id",suffixes=c("","_o")); M <- M[order(M$game_date,M$game_id),]
tm <- unique(M$team_abbreviation); off <- def <- setNames(rep(112,length(tm)),tm); last <- setNames(rep(as.Date("2000-01-01"),length(tm)),tm); st <- setNames(rep(0,length(tm)),tm)
a <- .08; F <- matrix(NA,nrow(M),6)
elo <- setNames(rep(1500,length(tm)),tm); elost <- setNames(rep(0,length(tm)),tm); M$elo <- 0
for (i in seq_len(nrow(M))) {
  h <- M$team_abbreviation[i]; w <- M$opponent_team_abbreviation[i]
  for (t in c(h,w)) if (st[t]!=M$season[i]) { if (st[t]>0) { off[t] <- .7*off[t]+.3*mean(off); def[t] <- .7*def[t]+.3*mean(def) }; st[t] <- M$season[i] }
  F[i,] <- c(off[h],def[h],off[w],def[w], as.numeric(M$game_date[i]-last[h]==1), as.numeric(M$game_date[i]-last[w]==1))
  ph <- M$points[i]; pw <- M$points_o[i]
  for (t in c(h,w)) if (elost[t]!=M$season[i]) { elo[t] <- .75*elo[t]+.25*1500; elost[t] <- M$season[i] }
  dE <- elo[h]-elo[w]+60; M$elo[i] <- dE; pe <- 1/(1+10^(-dE/400)); kk <- 20*((abs(ph-pw)+3)^.8)/(7.5+.006*abs(dE)); ris <- as.numeric(ph>pw)
  elo[h] <- elo[h]+kk*(ris-pe); elo[w] <- elo[w]-kk*(ris-pe)
  off[h] <- off[h]+a*(ph-off[h]); def[h] <- def[h]+a*(pw-def[h]); off[w] <- off[w]+a*(pw-off[w]); def[w] <- def[w]+a*(ph-def[w]); last[h] <- last[w] <- M$game_date[i]
}
M$diff <- (F[,1]-F[,2])-(F[,3]-F[,4]); M$somma <- F[,1]+F[,2]+F[,3]+F[,4]; M$bh <- F[,5]; M$bw <- F[,6]
M$margine <- M$points-M$points_o; M$totale <- M$points+M$points_o
al <- M[M$season>=2024,]
fm <- lm(margine ~ diff+elo+ass_points+ass_points_o+bh+bw, al); ft <- lm(totale ~ somma+ass_points+ass_points_o+bh+bw, al)
jsonlite::write_json(list(m=as.list(coef(fm)),t=as.list(coef(ft)),sm=sd(resid(fm)),st=sd(resid(ft)),off=as.list(off),def=as.list(def),elo=as.list(elo),fino=format(max(M$game_date))),"team.json",auto_unbox=TRUE,digits=7)
