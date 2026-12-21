## READ IN DATA #####
## modified 6/27/14

require(ggplot2)
require(plyr)
require(heplots)

setwd('~/Documents/professional/publications/korean_l2_baseline/revision_june_2014')
data <- read.table('production_data.txt',h=T)
data <- subset(data, sub!=103 & sub!=107)
data$sub = factor(data$sub)
data$sex <- ifelse(data$sub %in% c(101,103,104,106,107,109,110,111,113,114,115,117,118,119,124,127), "m","f")
data$adur_log = log(data$adur)
data$type = factor(data$type)
data$f0 = data$f0_numeric
data = ddply(data, .(sub, lang), mutate, f0_norm=(f0-mean(f0, na.rm=T))/sd(f0, na.rm=T),
             adur_norm=(adur_log-mean(adur_log, na.rm=T))/sd(adur_log, na.rm=T),
             adur_norm_raw = (adur-mean(adur, na.rm=T))/sd(adur, na.rm=T),
             cdur_norm=(cdur-mean(cdur, na.rm=T))/sd(cdur, na.rm=T))
data = ddply(data, .(sub, type), mutate, f0_norm_cat=(f0-mean(f0, na.rm=T))/sd(f0, na.rm=T),
             adur_norm_cat=(adur_log-mean(adur_log, na.rm=T))/sd(adur_log, na.rm=T),
             cdur_norm_cat=(cdur-mean(cdur, na.rm=T))/sd(cdur, na.rm=T))
data <- subset(data, cdur_norm_cat<=3)
data_pro <- data
data_pro_kor <- subset(data_pro, lang=="kor")
data_pro_kor$type = factor(data_pro_kor$type)
data_pro_eng <- subset(data_pro, lang=="eng" & (adur_norm<0.5|f0_norm<0.5|type==1))
data_pro_eng$type = factor(data_pro_eng$type)

agg_pro_eng <- ddply(data_pro_eng, .(sub, type, sex), summarize, adur=mean(adur_norm, na.rm=T), f0=mean(f0_norm, na.rm=T), cdur=mean(cdur_norm, na.rm=T))
agg_pro_kor <- ddply(data_pro_kor, .(sub, type, sex), summarize, adur=mean(adur_norm, na.rm=T), f0=mean(f0_norm, na.rm=T), cdur=mean(cdur_norm, na.rm=T))

data_per <- read.table('perception_data.txt', h=T)
data_per = subset(data_per, sub!=103 & sub!=104 & sub!=107)
data_per$sub = factor(data_per$sub)
data_per$adur = data_per$vot
data_per$cdur = data_per$closure
data_per$lang = ifelse(data_per$choice %in% c(0,1), "eng", "kor")
data_per$lang = factor(data_per$lang)
data_per <- ddply(data_per, .(lang), mutate, f0_norm = (f0-mean(f0))/sd(f0),
                  adur_norm = (vot-mean(vot))/sd(vot),
                  cdur_norm = (closure-mean(closure))/sd(closure))
data_per_kor = subset(data_per, lang=="kor")
data_per_kor$choice = ifelse(data_per_kor$choice=="asp","Aspirated", ifelse(data_per_kor$choice=="for","Fortis", ifelse(data_per_kor$choice=="len","Lenis", NA)))
data_per_kor$f0_level <- ifelse(data_per_kor$f0 < 255, (-1), ifelse(data_per_kor$f0 > 294, 1, 0))
data_per_eng = subset(data_per, lang=="eng")
data_per_eng$f0_level <- ifelse(data_per_eng$f0 < 169, (-1), ifelse(data_per_eng$f0 > 197, 1, 0))
data_per_eng$choice = as.numeric(as.character(data_per_eng$choice))

eng_data <- read.table('baseline_eng.txt',h=T)
eng_data <- subset(eng_data, cond=="neu")
eng_data$adur = as.numeric(as.character(eng_data$vot))
eng_data$f0 = as.numeric(as.character(eng_data$f0))
eng_data$adur_norm = with(eng_data, (adur-mean(adur))/sd(adur))
eng_data$f0_norm = with(eng_data, (f0-mean(f0))/sd(f0))
eng_data$f0_level <- ifelse(eng_data$f0 < 190, (-1), ifelse(eng_data$f0 > 210, 1, 0))
eng_data$sub = factor(eng_data$sub)
eng_data$choice = factor(eng_data$choice)

data_second <- read.table('results_plasticity.txt',h=T)
data_second <- subset(data_second, cond=="neu")
data_second$adur = as.numeric(as.character(data_second$vot))
data_second$f0 = as.numeric(as.character(data_second$f0))
data_second$adur_norm = with(data_second, (adur-mean(adur))/sd(adur))
data_second$f0_norm = with(data_second, (f0-mean(f0))/sd(f0))
data_second$sub = factor(data_second$sub)
data_second$choice = factor(data_second$choice)
data_second$cdur_norm=0

## grouped based on time spent in English-speaking country
time_in_eng <- c(102, 105, 108, 109, 115, 116, 117, 120)

## subjects showing prosodic breaks in English productions
pros_breaks_subs <- c(105, 109, 111, 113, 115, 117, 119, 121)

## PRODUCTION GRAPHS ##################################

graph_productions <- function(dataset, x_factor, y_factor, xlab, ylab, legend_labels, save, title){
  solid_colors =c(rgb(0,100,0,100,maxColorValue=255), rgb(154,50,205,100,maxColorValue=255), rgb(255,185,15,100,maxColorValue=255))
  colors=c(rgb(0,100,0,25,maxColorValue=255), rgb(154,50,205,25,maxColorValue=255), rgb(255,185,15,25,maxColorValue=255))
  with(dataset, plot(x_factor, y_factor, col = solid_colors[type], pch=c(21,24,22)[type], bg=colors[type], xlab = xlab, ylab = ylab, main=title))
  legend('topright', legend_labels, col=solid_colors, pt.bg = solid_colors, pch=c(21,24,22))
  if(save != ""){
    dev.copy(pdf, save, height=4.5, width=4)
    dev.off()
  }
}
graph_productions(data_pro_eng, data_pro_eng$adur_norm_raw, data_pro_eng$f0_norm, "VOT (normalized)", "f0 (normalized)", c("/b/   ","/p/   "), save="images/production/adur_f0_eng.pdf", title="English - f0 by VOT")
graph_productions(data_pro_kor, data_pro_kor$adur_norm_raw, data_pro_kor$f0_norm, "VOT (normalized)", "f0 (normalized)", c("/ph/    ","/p*/   ","/p/   "), save="images/production/adur_f0_kor.pdf", title="Korean - f0 by VOT")
graph_productions(data_pro_eng, data_pro_eng$adur_norm_raw, data_pro_eng$cdur_norm, "VOT (normalized)", "closure (normalized)", c("/b/   ","/p/   "), save="images/production/adur_cdur_eng.pdf", title="English - closure by VOT")
graph_productions(data_pro_kor, data_pro_kor$adur_norm_raw, data_pro_kor$cdur_norm, "VOT (normalized)", "closure (normalized)", c("/ph/    ","/p*/   ","/p/   "), save="images/production/adur_cdur_kor.pdf", title="Korean - closure by VOT")
graph_productions(data_pro_eng, data_pro_eng$f0_norm, data_pro_eng$cdur_norm, "f0 (normalized)", "closure (normalized)", c("/b/   ","/p/   "), save="images/production/f0_cdur_eng.pdf", title="English - closure by f0")
graph_productions(data_pro_kor, data_pro_kor$f0_norm, data_pro_kor$cdur_norm, "f0 (normalized)", "closure (normalized)", c("/ph/    ","/p*/   ","/p/   "), save="images/production/f0_cdur_kor.pdf", title="Korean - closure by f0")

graph_productions_ind <- function(dataset, x_factor, y_factor, xlab, ylab, save, title){
  solid_colors =c(rgb(0,100,0,100,maxColorValue=255), rgb(154,50,205,100,maxColorValue=255), rgb(255,185,15,100,maxColorValue=255))
  colors=c(rgb(0,100,0,75,maxColorValue=255), rgb(154,50,205,75,maxColorValue=255), rgb(255,185,15,75,maxColorValue=255))
  with(dataset, plot(x_factor, y_factor, col = solid_colors[type], pch=c(21,24,22)[type], bg=colors[type], xlab = xlab, ylab = ylab, main=title))
  if(save != ""){
    dev.copy(pdf, save, height=4.5, width=4)
    dev.off()
  }
}

setwd('/Users/jessamyns/Documents/professional/publications/korean_l2_baseline/revision_june_2015')
lapply(levels(data_pro_eng$sub), function(x){
  tmp <- subset(data_pro_eng, sub==x)
  subname = paste(x, "_eng_pro.pdf", sep="")
  graph_productions_ind(tmp, tmp$adur, tmp$f0, "VOT", "f0", paste("images/individual/", subname, sep=""), x)
})

## DISCRIMINANT ANALYSIS - PRODUCTION ###############

format_latex_table <- function(x){
  require(Hmisc)
  require(hash)
  latex(x, file = "")
  detach(package:Hmisc)
  detach(package:hash)
}

group_weights_pro <- sapply(list(data_pro_eng, subset(data_pro_kor, type!="asp"), subset(data_pro_kor, type!="len"), subset(data_pro_kor, type!="for")), function(x){
  data_agg <- ddply(x, .(sub, type), summarize, adur_norm = mean(adur_norm, na.rm=T),
                    f0_norm = mean(f0_norm, na.rm=T),
                    cdur_norm = mean(cdur_norm, na.rm=T))
  data_agg$type = factor(data_agg$type)
  # specify dataset - aggregated or not (x)?
  fit <- lda(type~adur_norm+f0_norm+cdur_norm, data=x, na.action="na.omit")
  fit$scaling
})
colnames(group_weights_pro) <- c("eng","for_len","for_asp","len_asp")
rownames(group_weights_pro) <- c("adur","f0","cdur")

ind_weights_pro = lapply(list(data_pro_eng, subset(data_pro_kor, type!="asp"), subset(data_pro_kor, type!="len"), subset(data_pro_kor, type!="for")), function(y){
  production_weights <- sapply(levels(y$sub), function(x){
    fit <- lda(type~adur_norm+f0_norm+cdur_norm, data=subset(y, sub==x), na.action="na.omit")
    fit$scaling
  })
  pro_weights <- data.frame(t(production_weights))
  colnames(pro_weights) = c("adur","f0","cdur")
  pro_weights$rel = abs(pro_weights$adur / (abs(pro_weights$f0)+abs(pro_weights$adur)))
  return(pro_weights)
})
names(ind_weights_pro) = c("eng","for_len","for_asp","len_asp")
all_weights <- cbind(ind_weights_pro[[1]], ind_weights_pro[[4]][,1:3], ind_weights_pro[[2]][,1:3], ind_weights_pro[[3]][,1:3])
all_weights <- all_weights[order(-all_weights$rel),]
all_weights <- cbind(all_weights[,1:3], all_weights[,5:ncol(all_weights)])
format_latex_table(round(all_weights, 2))

pro_weights_tranformed <- ind_weights_pro
pro_weights_tranformed$len_asp$adur = -1*(pro_weights_tranformed$len_asp$adur)
pro_weights_tranformed$len_asp$f0 = -1*(pro_weights_tranformed$len_asp$f0)
pro_weights_tranformed$len_asp$cdur = -1*(pro_weights_tranformed$len_asp$cdur)
pro_weights_tranformed$for_len$f0 = -1*(pro_weights_tranformed$for_len$f0)
pro_weights_tranformed$for_len$cdur = -1*(pro_weights_tranformed$for_len$cdur)
pro_weights_tranformed$for_asp$adur = -1*(pro_weights_tranformed$for_asp$adur)
pro_weights_tranformed$for_asp$f0 = -1*(pro_weights_tranformed$for_asp$f0)

per_weights_tranformed <- ind_weights_per
per_weights_tranformed$len_asp$adur = -1*(per_weights_tranformed$len_asp$adur)
per_weights_tranformed$len_asp$f0 = -1*(per_weights_tranformed$len_asp$f0)
per_weights_tranformed$len_asp$cdur = -1*(per_weights_tranformed$len_asp$cdur)
per_weights_tranformed$for_len$f0 = -1*(per_weights_tranformed$for_len$f0)
per_weights_tranformed$for_len$cdur = -1*(per_weights_tranformed$for_len$cdur)
per_weights_tranformed$for_asp$adur = -1*(per_weights_tranformed$for_asp$adur)
per_weights_tranformed$for_asp$f0 = -1*(per_weights_tranformed$for_asp$f0)

tmp <- per_weights_tranformed
lapply(list(tmp$eng, tmp$len_asp, tmp$for_len, tmp$for_asp), function(x){
  t.test(x$adur, x$f0, paired=T)
})

## boxplots of coefficients

make.boxplot <- function(data, save="", yrange=c(0,5), title=""){
  boxplot((data), xaxt="n",
          #ylim = yrange,
          ylab = "LDA-coefficient", main=title,
          col="gray", boxwex=.5)
  axis(1, at=(1:3), labels = c("VOT","f0","clos."), xlab="Dimension")
  abline(h=0, lty=2)
  if(save != ""){
    dev.copy(pdf, save, height = 4.5, width = 3.5)
    dev.off()
  }
}

tmp <- pro_weights_tranformed
make.boxplot(tmp$for_len[1:3], "images/production/coefficients_for_len.pdf", yrange = c(-1, 5), title="Fortis/Lenis (K)")
make.boxplot(tmp$for_asp[1:3], "images/production/coefficients_for_asp.pdf", yrange = c(-1, 5), title="Aspirated/Fortis (K)")
make.boxplot(tmp$len_asp[1:3], "images/production/coefficients_len_asp.pdf", yrange = c(-1, 5), title="Aspirated/Lenis (K)")
make.boxplot(tmp$eng[1:3], "images/production/coefficients_eng.pdf", yrange = c(-1, 5), title="Voiced/Voiceless (EN)")

tmp <- per_weights_tranformed
make.boxplot(tmp$eng[2:4], "images/perception/coefficients_eng.pdf", yrange=c(-5, 10), title="Voiced/Voiceless (EN)")
make.boxplot(tmp$for_asp[2:4], "images/perception/coefficients_for_asp.pdf", yrange=c(-5, 10), title="Aspirated/Fortis (K)")
make.boxplot(tmp$len_asp[2:4], "images/perception/coefficients_len_asp.pdf", yrange=c(-5, 10), title="Aspirated/Lenis (K)")
make.boxplot(tmp$for_len[2:4], "images/perception/coefficients_for_len.pdf", yrange=c(-5, 10), title="Fortis/Lenis (K)")

## does relative weighting in Korean for-len predict relative weighting in English?

eng.dom <- ifelse(abs(ind_weights_pro$eng$adur)>abs(ind_weights_pro$eng$f0), T, F)
kor.dom <- ifelse(abs(ind_weights_pro$for_len$adur)>abs(ind_weights_pro$for_len$f0), T, F)
compare <- data.frame(sub = rownames(ind_weights_pro$eng), eng = eng.dom, kor = kor.dom)

## based on experience
time_in_eng <- c(102, 105, 108, 109, 115, 116, 117, 120)

tmp <- ind_weights_pro$eng
tmp$sub = rownames(tmp)
tmp$exp <- ifelse(tmp$sub %in% time_in_eng, T, F)
t.test(adur~exp, tmp)
t.test(f0~exp, tmp)

## ANOVAs - GROUP PRODUCTION #########################

tmp_len_asp <- subset(agg_pro_kor, type=="len"|type=="asp")
tmp_len_for <- subset(agg_pro_kor, type=="len"|type=="for")
tmp_for_asp <- subset(agg_pro_kor, type=="for"|type=="asp")
dflist = list(agg_pro_eng, tmp_len_asp, tmp_len_for, tmp_for_asp)

factorlist=list(adur = data_agg$adur, f0 = data_agg$f0, cdur = data_agg$cdur)
lapply(dflist, function(x){
  factorlist = list(adur = x$adur, f0 = x$f0, cdur = x$cdur)
  lapply(factorlist, function(y){
    mdl <- aov(y~type+Error(sub/type), data=x)
    f = summary(mdl)[[2]][[1]][[4]][1]
    p = summary(mdl)[[2]][[1]][[5]][1]
    x$type = factor(x$type)
    print(levels(x$type))
    print(f)
    print(p)
    return(list(types = levels(x$type), stats = c(f, p)))
  })
})

# check m/f differences

summary(aov(adur~type*sex+Error(sub/type), data=agg_pro_eng))
summary(aov(f0~type*sex+Error(sub/type), data=agg_pro_eng))
summary(aov(adur~type*sex + Error(sub/type), data=tmp_len_asp))
summary(aov(f0~type*sex + Error(sub/type), data=tmp_len_asp))

## GROUP REGRESSION - PERCEPTION ####################

require(foreign)
require(nnet)
require(reshape2)
require(ggplot2)

multi_regress <- function(dataset, lang, cdur = T){
  if(cdur!=T){
    test_norm_no_inter <- multinom(choice~adur_norm+f0_norm, data = dataset)
    test_norm_inter <- multinom(choice~adur_norm*f0_norm, data = dataset)
  }else{
    test_norm_no_inter <- multinom(choice~adur_norm+f0_norm+cdur_norm, data = dataset)
    test_norm_inter <- multinom(choice~adur_norm*f0_norm*cdur_norm, data = dataset)
  }
  z <- summary(test_norm_inter)$coefficients/summary(test_norm_inter)$standard.errors
  p <- (1-pnorm(abs(z), 0, 1)) * 2
  test <- test_norm_inter
  if(lang=="eng"){
    rows <- sapply((1:length(summary(test)$coefficients)), function(i){
      new.row = round(c(summary(test)$coefficients[i], z[i], p[i]), 2)
    })
  }else{
    rows <- sapply((1:ncol(summary(test)$coefficients)), function(i){
      new.row = round(c(summary(test)$coefficients[1,i], z[1,i], p[1,i], summary(test)$coefficients[2,i], z[2,i], p[2,i]), 2)
    })
  }
  rows = data.frame(rows)
  colnames(rows) = names(summary(test)$coefficients)
  format_latex_table(t(rows))
}
multi_regress(data_per_eng, "eng")

## GROUP PERCEPTION GRAPHS #####

data <- data_per_kor
data$len_choice = ifelse(data$choice == "Lenis", 1, 0)
data$asp_choice = ifelse(data$choice == "Aspirated", 1, 0)
data$for_choice = ifelse(data$choice == "Fortis", 1, 0)
ramp <- colorRamp(c("steelblue","white"))

all <- theme(legend.position = "none", plot.title=element_text(size=rel(1.5)), axis.text=element_text(size=rel(1)), axis.title=element_text(size=rel(1.3))) 
vot_x <- scale_x_continuous(breaks = seq(-1.5, 1.5, length.out=7), labels=levels(as.factor(data$vot))) 
f0_x <- scale_x_continuous(breaks = seq(min(data$f0_norm), max(data$f0_norm), length.out=7), labels=levels(as.factor(data$f0))) 
f0_y <- scale_y_continuous(breaks = seq(min(data$f0_norm), max(data$f0_norm), length.out=7), labels=levels(as.factor(data$f0))) 
cdur_y <- scale_y_continuous(breaks = seq(min(data$cdur_norm), max(data$cdur_norm), length.out=3), labels=c(25, 75, 125)) 

kor1 <- ddply(data, .(adur_norm, f0_norm), summarize, fortis = mean(for_choice), lenis = mean(len_choice), asp = mean(asp_choice))
max.resp = max(kor1$fortis)
plot <- ggplot(kor1, aes(adur_norm, f0_norm)) + labs(title="% Fortis response", x="VOT (ms)", y="f0 (Hz)") +geom_tile(aes(fill=fortis), colour="white") + scale_fill_gradient(low="white", high=rgb(ramp(1-max.resp), max=255))
plot + all + vot_x+f0_y
ggsave("images/perception/for_f0_adur.pdf")
max.resp = max(kor1$lenis)
(plot <- ggplot(kor1, aes(adur_norm, f0_norm)) + labs(title="% Lenis response", x="VOT (ms)", y="f0 (Hz)") + geom_tile(aes(fill=lenis), colour="white") + scale_fill_gradient(low="white", high=rgb(ramp(1-max.resp), max=255)))
plot + all + vot_x+f0_y
ggsave("images/perception/len_f0_adur.pdf")
max.resp = max(kor1$asp)
(plot <- ggplot(kor1, aes(adur_norm, f0_norm)) + labs(title="% Aspirated response", x="VOT (ms)", y="f0 (Hz)") + geom_tile(aes(fill=asp), colour="white") + scale_fill_gradient(low="white", high=rgb(ramp(1-max.resp), max=255)))
plot + all + vot_x+f0_y
ggsave("images/perception/asp_f0_adur.pdf")
kor1 <- ddply(data, .(adur_norm, cdur_norm), summarize, fortis = mean(for_choice), lenis = mean(len_choice), asp = mean(asp_choice))
max.resp = max(kor1$fortis)
(plot <- ggplot(kor1, aes(adur_norm, cdur_norm)) + labs(title="% Fortis response", x="VOT (ms)", y="closure (ms)") + geom_tile(aes(fill=fortis), colour="white") + scale_fill_gradient(low="white", high=rgb(ramp(1-max.resp), max=255)))
plot + all + vot_x+cdur_y
ggsave("images/perception/for_cdur_adur.pdf")
max.resp = max(kor1$lenis)
(plot <- ggplot(kor1, aes(adur_norm, cdur_norm)) + labs(title="% Lenis response", x="VOT (ms)", y="closure (ms)") + geom_tile(aes(fill=lenis), colour="white") + scale_fill_gradient(low="white", high=rgb(ramp(1-max.resp), max=255)))
plot + all + vot_x+cdur_y
ggsave("images/perception/len_cdur_adur.pdf")
max.resp = max(kor1$asp)
(plot <- ggplot(kor1, aes(adur_norm, cdur_norm)) + labs(title="% Aspirated response", x="VOT (ms)", y="closure (ms)") + geom_tile(aes(fill=asp), colour="white") + scale_fill_gradient(low="white", high=rgb(ramp(1-max.resp), max=255)))
plot + all + vot_x+cdur_y
ggsave("images/perception/asp_cdur_adur.pdf")
kor1 <- ddply(data, .(f0_norm, cdur_norm), summarize, fortis = mean(for_choice), lenis = mean(len_choice), asp = mean(asp_choice))
max.resp = max(kor1$fortis)
(plot <- ggplot(kor1, aes(f0_norm, cdur_norm)) + labs(title="% Fortis response", x="f0 (Hz)", y="closure (ms)") + geom_tile(aes(fill=fortis), colour="white") + scale_fill_gradient(low="white", high=rgb(ramp(1-max.resp), max=255)))
plot + all + f0_x+cdur_y
ggsave("images/perception/for_cdur_f0.pdf")
max.resp = max(kor1$lenis)
(plot <- ggplot(kor1, aes(f0_norm, cdur_norm)) + labs(title="% Lenis response", x="f0 (Hz)", y="closure (ms)") + geom_tile(aes(fill=lenis), colour="white") + scale_fill_gradient(low="white", high=rgb(ramp(1-max.resp), max=255)))
plot + all + f0_x+cdur_y
ggsave("images/perception/len_cdur_f0.pdf")
max.resp = max(kor1$asp)
(plot <- ggplot(kor1, aes(f0_norm, cdur_norm)) + labs(title="% Aspirated response", x="f0 (Hz)", y="closure (ms)") + geom_tile(aes(fill=asp), colour="white") + scale_fill_gradient(low="white", high=rgb(ramp(1-max.resp), max=255)))
plot + all + f0_x+cdur_y
ggsave("images/perception/asp_cdur_f0.pdf")


## heat plots - English
data <- data_per_eng
data$choice = as.numeric(as.character(data$choice))
ramp <- colorRamp(c("steelblue","white"))

all <- theme(legend.position = "none", plot.title=element_text(size=rel(1.5)), axis.text=element_text(size=rel(1)), axis.title=element_text(size=rel(1.3))) 
vot_x <- scale_x_continuous(breaks = seq(-1.5, 1.5, length.out=7), labels=levels(as.factor(data$vot))) 
f0_x <- scale_x_continuous(breaks = seq(min(data$f0_norm), max(data$f0_norm), length.out=7), labels=levels(as.factor(data$f0))) 
f0_y <- scale_y_continuous(breaks = seq(min(data$f0_norm), max(data$f0_norm), length.out=7), labels=levels(as.factor(data$f0))) 
cdur_y <- scale_y_continuous(breaks = seq(min(data$cdur_norm), max(data$cdur_norm), length.out=3), labels=c(40, 80, 120)) 

kor1 <- ddply(data, .(adur_norm, f0_norm), summarize, choice = mean(choice))
max.resp = max(kor1$choice)
plot <- ggplot(kor1, aes(adur_norm, f0_norm)) + labs(title="% Voiceless response", x="VOT (ms)", y="f0 (Hz)") +geom_tile(aes(fill=choice), colour="white") + scale_fill_gradient(low="white", high=rgb(ramp(1-max.resp), max=255))
plot + all + vot_x+f0_y
ggsave("images/perception/f0_adur_eng.pdf")
kor1 <- ddply(data, .(adur_norm, cdur_norm), summarize, choice = mean(choice))
max.resp = max(kor1$choice)
plot <- ggplot(kor1, aes(adur_norm, cdur_norm)) + labs(title="% Voiceless response", x="VOT (ms)", y="closure (ms)") +geom_tile(aes(fill=choice), colour="white") + scale_fill_gradient(low="white", high=rgb(ramp(1-max.resp), max=255))
plot + all + vot_x+cdur_y
ggsave("images/perception/cdur_adur_eng.pdf")
kor1 <- ddply(data, .(f0_norm, cdur_norm), summarize, choice = mean(choice))
max.resp = max(kor1$choice)
plot <- ggplot(kor1, aes(f0_norm, cdur_norm)) + labs(title="% Voiceless response", x="f0 (Hz)", y="closure (ms)") +geom_tile(aes(fill=choice), colour="white") + scale_fill_gradient(low="white", high=rgb(ramp(1-max.resp), max=255))
plot + all + f0_x+cdur_y
ggsave("images/perception/cdur_f0_eng.pdf")

## LOGIT CURVES FOR PERCEPTION #########

## multinomial logit curves
require(foreign)
require(nnet)
require(reshape2)
require(ggplot2)

graph_logit_curve <- function(data, lang, inter=F, save = ""){
  colors = scale_colour_manual(values=rev(gray(seq(0,1,length.out=length(levels(factor(data$f0_level)))+1)))[-1]) 
  theme = theme(panel.background=element_blank())
  if(inter==T){
    test = multinom(choice~adur*f0_level*cdur_norm, data = data)
  }else{test = multinom(choice~adur+f0_level+cdur_norm, data = data)}
  print(summary(test))
  tmp <- data.frame(f0_level = rep(levels(factor(data$f0_level)), each=50), adur = rep(seq(min(data$adur), max(data$adur), length.out=50), length(levels(factor(data$f0_level)))), cdur_norm= mean(data$cdur_norm))
  tmp$f0_level = as.numeric(as.character(tmp$f0_level))
  pp.write <- cbind(tmp, predict(test, newdata=tmp, type="probs", se=T))
  pp.write <- pp.write[-3]
  reshaped <- melt(pp.write, id.vars <- c("adur","f0_level"), value.name="Probability")
  reshaped$f0_level = factor(reshaped$f0_level, levels = c(-1, 0, 1), labels=c("low","mid","high"))
  if(lang=="eng"){
    pl <- ggplot(reshaped, aes(x = adur, y=Probability, color = f0_level)) + geom_line()
    data$choice = as.numeric(as.character(data$choice))
    real_data <- ddply(data, .(adur, f0_level), summarize, choice=mean(choice, na.rm=T))
    real_data$f0_level = factor(real_data$f0_level, labels=c("low","mid","high"))
    pl <- pl + geom_point(data=real_data, aes(x=adur, y=choice, color=f0_level)) + colors + theme
    pl + xlab("VOT (ms)") + ylab("Probability 'voiceless' resp.")
  }else{
    data$choice_len = ifelse(data$choice=="Lenis", 1, 0)
    data$choice_for = ifelse(data$choice=="Fortis", 1, 0)
    data$choice_asp = ifelse(data$choice=="Aspirated", 1, 0)
    pl <- ggplot(data=reshaped, aes(x = adur, y=Probability, color=f0_level))
    pl <- pl+facet_grid(.~variable, scales="free")
    pl <- pl + layer(data = subset(reshaped, variable=="Aspirated"), geom=c("line"))
    real_data <- ddply(data, .(adur, f0_level), summarize, choice=mean(choice_asp, na.rm=T))
    real_data$f0_level = factor(real_data$f0_level, labels = c("low","mid","high"))
    real_data$variable="Aspirated"
    pl <- pl + geom_point(data = real_data, aes(x=adur, y=choice, color=f0_level))
    pl <- pl + layer(data = subset(reshaped, variable=="Fortis"), geom=c("line"))
    real_data <- ddply(data, .(adur, f0_level), summarize, choice=mean(choice_for, na.rm=T))
    real_data$f0_level = factor(real_data$f0_level, labels = c("low","mid","high"))
    real_data$variable="Fortis"
    pl <- pl + geom_point(data = real_data, aes(x=adur, y=choice, color=f0_level))
    pl <- pl + layer(data = subset(reshaped, variable=="Lenis"), geom=c("line"))
    real_data <- ddply(data, .(adur, f0_level), summarize, choice=mean(choice_len, na.rm=T))
    real_data$f0_level = factor(real_data$f0_level, labels = c("low","mid","high"))
    real_data$variable="Lenis"
    pl <- pl + geom_point(data = real_data, aes(x=adur, y=choice, color=f0_level))+ colors + theme
    pl + xlab("VOT (ms)")
  }
  if(save!=""){
    if(lang=="kor"){
      ggsave(save, width=4, height=5)
    }else{
      ggsave(save, width=4, height=2.5)
    }
    #dev.off()
  }else{
    pl+xlab("VOT (ms)")
  }
}

data_per_eng_f0 <- subset(data_per_eng, sub%in% c(118, 106, 101, 108, 119, 116, 113, 105, 114))
data_per_eng_both <- subset(data_per_eng, sub %in% c(115, 117, 110, 111, 112, 102, 120, 122, 121))
data_per_eng_vot <- subset(data_per_eng, sub%in% c(109, 123, 124))
graph_logit_curve(data_per_kor, "kor", inter=T, save="images/perception/kor_logit_inter.pdf")
graph_logit_curve(data_per_kor, "kor", inter=F, save="")
graph_logit_curve(subset(eng_data, adur<50), "eng", inter=F, save="images/perception/eng_logit_control.pdf")     
graph_logit_curve(data_per_eng, "eng", inter=T, save="images/perception/eng_logit_inter.pdf")    
graph_logit_curve(data_per_eng, "eng", inter=F, save="images/perception/eng_logit_no_inter.pdf")    
graph_logit_curve(data_per_eng_f0, "eng", inter=T, save="images/perception/eng_f0_logit_inter.pdf")    
graph_logit_curve(data_per_eng_f0, "eng", inter=F, save="images/perception/eng_f0_logit_no_inter.pdf")    
graph_logit_curve(data_per_eng_vot, "eng", inter=T, save="images/perception/eng_vot_logit_inter.pdf")    
graph_logit_curve(data_per_eng_vot, "eng", inter=F, save="images/perception/eng_vot_logit_no_inter.pdf")    
graph_logit_curve(data_per_eng_both, "eng", inter=T, save="images/perception/eng_both_logit_inter.pdf")    
graph_logit_curve(data_per_eng_both, "eng", inter=F, save="images/perception/eng_both_logit_no_inter.pdf")    

graph_logit_curve(subset(data_per_kor, choice!="Lenis"), "eng", inter=F, save="")     

## INDIVIDUAL REGRESSION - PERCEPTION ####################

ind_weights_per <- lapply(list(data_per_eng, subset(data_per_kor, choice!="Aspirated"), subset(data_per_kor, choice!="Lenis"), subset(data_per_kor, choice!="Fortis")), function(x){
  x$choice = factor(x$choice)
  weights = ddply(x, .(sub), summarize,
                  adur = round(summary(glm(choice~adur_norm+f0_norm+cdur_norm, family="binomial"))$coefficients[2,1], 2),
                  f0 = round(summary(glm(choice~adur_norm+f0_norm+cdur_norm, family="binomial"))$coefficients[3,1], 2),
                  cdur = round(summary(glm(choice~adur_norm+f0_norm+cdur_norm, family="binomial"))$coefficients[4,1], 2))
  weights$rel = round(abs(weights$adur/(abs(weights$adur) + abs(weights$f0))), 2)
  return(weights)
})
names(ind_weights_per) = c("eng","for_len","for_asp","len_asp")

all_weights <- cbind(ind_weights_per[[1]], ind_weights_per[[4]][,2:4], ind_weights_per[[2]][,2:4], ind_weights_per[[3]][,2:4])
rownames(all_weights) = ind_weights_per[[1]]$sub
all_weights <- all_weights[order(-all_weights$rel),]
all_weights <- cbind(all_weights[,2:4], all_weights[,6:ncol(all_weights)])
format_latex_table(round(all_weights, 2))

ind_weights_per_with_p <- lapply(list(data_per_eng, subset(data_per_kor, choice!="Aspirated"), subset(data_per_kor, choice!="Lenis"), subset(data_per_kor, choice!="Fortis")), function(x){
  x$choice = factor(x$choice)
  weights = ddply(x, .(sub), summarize,
                  adur = round(summary(glm(choice~adur_norm+f0_norm+cdur_norm, family="binomial"))$coefficients[2,1], 2),
                  adurp = round(summary(glm(choice~adur_norm+f0_norm+cdur_norm, family="binomial"))$coefficients[2,4], 4),
                  f0 = round(summary(glm(choice~adur_norm+f0_norm+cdur_norm, family="binomial"))$coefficients[3,1], 2),
                  f0p = round(summary(glm(choice~adur_norm+f0_norm+cdur_norm, family="binomial"))$coefficients[3,4], 4),
                  cdur = round(summary(glm(choice~adur_norm+f0_norm+cdur_norm, family="binomial"))$coefficients[4,1], 2),
                  cdurp = round(summary(glm(choice~adur_norm+f0_norm+cdur_norm, family="binomial"))$coefficients[4,4], 4))
weights$rel = round(abs(weights$adur/(abs(weights$adur) + abs(weights$f0))), 2)
  return(weights)
})
names(ind_weights_per_with_p) = c("eng","for_len","for_asp","len_asp")

## get means of all columns
sapply((1:ncol(all_weights)), function(x){
  round(mean(all_weights[,x]), 2)
})

                                             
ind_weights_per$eng[order(-ind_weights_per$eng$adur_norm),]

## COMPARE INDIVIDUAL PRODUCTION/PERCEPTION WEIGHTS ###########

ind_weights_eng <- data.frame(adur_pro = ind_weights_pro$eng$adur, f0_pro = ind_weights_pro$eng$f0, cdur_pro = ind_weights_pro$eng$cdur,
                              adur_per = ind_weights_per$eng$adur, f0_per = ind_weights_per$eng$f0, cdur_per = ind_weights_per$eng$cdur)

ind_weights_for_len <- data.frame(adur_pro = ind_weights_pro$for_len$adur, f0_pro = ind_weights_pro$for_len$f0, cdur_pro = ind_weights_pro$for_len$cdur,
                              adur_per = ind_weights_per$for_len$adur, f0_per = ind_weights_per$for_len$f0, cdur_per = ind_weights_per$for_len$cdur)

ind_weights_for_asp <- data.frame(adur_pro = ind_weights_pro$for_asp$adur, f0_pro = ind_weights_pro$for_asp$f0, cdur_pro = ind_weights_pro$for_asp$cdur,
                                  adur_per = ind_weights_per$for_asp$adur, f0_per = ind_weights_per$for_asp$f0, cdur_per = ind_weights_per$for_asp$cdur)

ind_weights_len_asp <- data.frame(adur_pro = ind_weights_pro$len_asp$adur, f0_pro = ind_weights_pro$len_asp$f0, cdur_pro = ind_weights_pro$len_asp$cdur,
                                  adur_per = ind_weights_per$len_asp$adur, f0_per = ind_weights_per$len_asp$f0, cdur_per = ind_weights_per$len_asp$cdur)


subs = rownames(ind_weights_pro$eng)
plot_by_sub <- function(xdata, ydata, title, save=""){
  plot.new()
  print(range(xdata))
  print(range(ydata))
  plot.window(xlim=c(min(range(xdata))-.5*sd(range(xdata)), max(range(xdata))+.5*sd(range(xdata))),
              ylim=c(min(range(ydata))-.5*sd(range(ydata)), max(range(ydata)+.5*sd(range(ydata)))))
  axis(1)
  axis(2)
  title(xlab="Production", ylab="Perception", main=title)
  text(x=xdata, y=ydata, labels=as.character(subs))
  if(save != ""){
    dev.copy(pdf, save, height=4.5, width=4)
    dev.off()
  }}

plot_by_sub((ind_weights_pro$eng)$adur, (ind_weights_per$eng)$adur, "", "images/per_pro_weights_adur.pdf")
plot_by_sub((ind_weights_pro$eng)$f0, (ind_weights_per$eng)$f0, "", "images/per_pro_weights_f0.pdf")
plot_by_sub((ind_weights_pro$eng)$cdur, (ind_weights_per$eng)$cdur, "", "images/per_pro_weights_cdur.pdf")

plot_by_sub((ind_weights_pro$for_len)$adur, (ind_weights_per$for_len)$adur, "Aspiration")
plot_by_sub((ind_weights_pro$for_len)$f0, (ind_weights_per$for_len)$f0, "f0")
plot_by_sub((ind_weights_pro$for_len)$cdur, (ind_weights_per$for_len)$cdur, "Closure")

plot_by_sub((ind_weights_pro$for_asp)$adur, (ind_weights_per$for_asp)$adur, "Aspiration")
plot_by_sub((ind_weights_pro$for_asp)$f0, (ind_weights_per$for_asp)$f0, "f0")
plot_by_sub((ind_weights_pro$for_asp)$cdur, (ind_weights_per$for_asp)$cdur, "Closure")

plot_by_sub((ind_weights_pro$len_asp)$adur, (ind_weights_per$len_asp)$adur, "Aspiration")
plot_by_sub((ind_weights_pro$len_asp)$f0, (ind_weights_per$len_asp)$f0, "f0")
plot_by_sub((ind_weights_pro$len_asp)$cdur, (ind_weights_per$len_asp)$cdur, "Closure")

## plot individual production weights against each other
subs = rownames(ind_weights_pro$eng)
plot_by_sub_pro <- function(xdata, ydata, save="", ylab, line=F){
  plot.new()
  print(range(xdata))
  print(range(ydata))
  plot.window(xlim=c(0, 1.1), ylim=c(0, 1.1))
  axis(1)
  axis(2)
  title(xlab="English", ylab=ylab)
  text(x=xdata, y=ydata, labels=as.character(subs))
  if(line==T){
    abline(lm(ydata~xdata))
  }
  if(save != ""){
    dev.copy(pdf, save, height=4.5, width=4)
    dev.off()
  }}

plot_by_sub_pro((ind_weights_pro$eng)$rel, (ind_weights_pro$for_len)$rel, "images/pro_pro_weights_for_len.pdf", "Fortis/Lenis", line=T)
plot_by_sub_pro((ind_weights_pro$eng)$rel, (ind_weights_pro$len_asp)$rel, "images/pro_pro_weights_len_asp.pdf", "Lenis/Aspirated")
plot_by_sub_pro((ind_weights_pro$eng)$rel, (ind_weights_pro$for_asp)$rel, "images/pro_pro_weights_for_asp.pdf", "Fortis/Aspirated")

## COMPARE ACROSS SESSIONS


ind_weights_second <- ddply(data_second, .(sub), summarize, 
                            adur = round(summary(glm(choice~adur_norm+f0_norm+cdur_norm, family="binomial"))$coefficients[2,1], 2),
                            f0 = round(summary(glm(choice~adur_norm+f0_norm+cdur_norm, family="binomial"))$coefficients[3,1], 2))

ind_weights_second <- subset(ind_weights_second, sub %in% intersect(levels(data_second$sub), levels(data_per_eng$sub)))
ind_weights_first <- subset(ind_weights_per$eng, sub %in% intersect(levels(data_second$sub), levels(data_per_eng$sub)))

data <- data.frame(adur2=ind_weights_second$adur, adur1 = ind_weights_first$adur)
ggplot(data,aes(adur2, adur1))+stat_summary(fun.data=mean_cl_normal) + 
  geom_smooth(method='lm', color="black", se=F)+theme_bw()+
  xlab("Second visit")+ylab("First visit")+theme(text = element_text(size=14))
data <- data.frame(f02=ind_weights_second$f0, f01 = ind_weights_first$f0)
ggplot(data,aes(f02, f01))+stat_summary(fun.data=mean_cl_normal) + 
  geom_smooth(method='lm', color="black", se=F)+theme_bw()+
  xlab("Second visit")+ylab("First visit")+theme(text = element_text(size=14))

## Older
plot.across <- function(xdata, ydata, save=""){
  subs = levels(factor(ind_weights_first$sub))
  plot.new()
  plot.window(xlim=c(min(range(xdata))-.5*sd(range(xdata)), max(range(xdata))+.5*sd(range(xdata))),
              ylim=c(min(range(ydata))-.5*sd(range(ydata)), max(range(ydata)+.5*sd(range(ydata)))))
  axis(1)
  axis(2)
  plot(ydata~xdata, xlab="Experiment 2a", ylab="Experiment 2")
  abline(lm(ydata~xdata))
  if(save != ""){
    dev.copy(pdf, save, height=4.5, width=4)
    dev.off()
  }}

plot.across(ind_weights_second$adur, ind_weights_first$adur, "images/across_sessions_adur.pdf")
plot.across(ind_weights_second$f0, ind_weights_first$f0, "images/across_sessions_f0.pdf")
cor(ind_weights_first$adur, ind_weights_second$adur)
summary(lm(ind_weights_second$adur~ind_weights_first$adur))
cor(ind_weights_first$f0, ind_weights_second$f0)
summary(lm(ind_weights_second$f0~ind_weights_first$f0))


## correlations
lapply(list(ind_weights_eng, ind_weights_for_len, ind_weights_for_asp, ind_weights_len_asp), function(x){
  print(with(x, cor(adur_pro, adur_per)))
  print(summary(lm(adur_pro~adur_per, x))$coefficients)
  print(with(x, cor(f0_pro, f0_per)))
  print(summary(lm(f0_pro~f0_per, x))$coefficients)
  print(with(x, cor(cdur_pro, cdur_per)))
  print(summary(lm(cdur_pro~cdur_per, x))$coefficients)
  })

# Check w/ proficiency
weights$time_in_eng <- ifelse(weights$sub%in%time_in_eng, "experience", "no.experience")
lapply(list(adur=weights$adur_per, f0 = weights$f0_per, cdur = weights$cdur_per, rel = weights$adur_norm), function(x){
  with(weights, t.test(x~time_in_eng, var.equal=T))
})
# Graphs
p <- ggplot(weights, aes(factor(time_in_eng), adur_per))
plot1 = p + geom_boxplot(aes(fill=factor(time_in_eng))) +
  scale_fill_manual(values=c("gray","white")) +
  labs(x = "", y = "Beta-coefficient", title = "Aspiration") +
  theme(legend.position="none", axis.text=element_text(size=14),axis.title=element_text(size=14), title=element_text(size=15)) 

p <- ggplot(weights, aes(factor(time_in_eng), f0_per))
plot2 = p + geom_boxplot(aes(fill=factor(time_in_eng))) +
  scale_fill_manual(values=c("gray","white")) +
  labs(x = "", y = "Beta-coefficient", title = "f0") +
  theme(legend.position="none", axis.text=element_text(size=14),axis.title=element_text(size=14), title=element_text(size=15)) 

grid.arrange(plot1, plot2, ncol=2)

## CLASSIFICATION ACCURACIES #####
require(MASS)
data_per_eng$quad = factor(ifelse(data_per_eng$adur_norm>0&data_per_eng$f0_norm>0, 'I', 
                           ifelse(data_per_eng$adur_norm>0&data_per_eng$f0_norm<0, 'II',
                                  ifelse(data_per_eng$adur_norm<0&data_per_eng$f0_norm<0, 'III',
                                         ifelse(data_per_eng$adur_norm<0&data_per_eng$f0_norm>0, 'IV', NA)))))

tmp <- subset(data_per_eng, quad=='I'|quad=='III')
fit <- lda(choice~adur+f0+cdur, data=tmp, CV=T)
correct <- ifelse(fit$class==tmp$choice, 1, 0)
mean(correct)

## OLDER


## Production: 

require(MASS)
data <- data_pro_kor
acc_kor <- sapply(levels(data$sub), function(x){
  tmp <- subset(data, sub==x)
  sapply(list(len_for = subset(tmp, type!="asp"), len_asp = subset(tmp, type!="for"), for_asp = subset(tmp, type!="len"), all = tmp), function(y){
    sapply(list(adur=y$adur_norm, f0=y$f0_norm, cdur=y$cdur_norm), function(z){
      fit <- lda(type ~ z, data = y, na.action="na.omit", CV=T)
      correct <- ifelse(fit$class==y$type, 1, 0)
      print(mean(correct))
    })
  })
})
acc_kor = t(acc_kor)
colnames(acc_kor) = c("len_for_adur","len_for_f0","len_for_cdur","len_asp_adur","len_asp_f0","len_asp_cdur","for_asp_adur","for_asp_f0","for_asp_cdur", "all_adur","all_f0","all_cdur")

# and in English:

data <- data_pro_eng
acc_eng <- sapply(levels(data$sub), function(x){
  tmp <- subset(data, sub==x)
  sapply(list(subset(tmp)), function(y){
    sapply(list(adur=y$adur_norm, f0=y$f0_norm, cdur=y$cdur_norm), function(z){
      fit <- lda(type ~ z, data = y, na.action="na.omit", CV=T)
      correct <- ifelse(fit$class==y$type, 1, 0)
      print(mean(correct))
    })
  })
})
acc_eng = data.frame(t(acc_eng))
colnames(acc_eng) = c("eng_adur","eng_f0","eng_cdur")

acc_pro <- data.frame(cbind(acc_kor, acc_eng))
acc_pro$eng_rel <- acc_pro$eng_adur/acc_pro$eng_f0

## PERCEPTION
data <- data_per_kor
data$choice = factor(data$choice)
acc_kor <- sapply(levels(data$sub), function(x){
  tmp <- subset(data, sub==x)
  sapply(list(len_for = subset(tmp, choice!="asp"), len_asp = subset(tmp, choice!="for"), for_asp = subset(tmp, choice!="len"), all = tmp), function(y){
    sapply(list(adur=y$adur_norm, f0=y$f0_norm, cdur=y$cdur_norm), function(z){
      fit <- lda(choice ~ z, data = y, na.action="na.omit", CV=T)
      correct <- ifelse(fit$class==y$choice, 1, 0)
      print(mean(correct))
    })
  })
})
acc_kor = t(acc_kor)
colnames(acc_kor) = c("len_for_adur","len_for_f0","len_for_cdur","len_asp_adur","len_asp_f0","len_asp_cdur","for_asp_adur","for_asp_f0","for_asp_cdur", "all_adur","all_f0","all_cdur")

data <- data_per_eng
data$choice = factor(data$choice)
acc_eng <- sapply(levels(data$sub), function(x){
  tmp <- subset(data, sub==x)
  sapply(list(subset(tmp)), function(y){
    sapply(list(adur=y$adur_norm, f0=y$f0_norm, cdur=y$cdur_norm), function(z){
      fit <- lda(choice ~ z, data = y, na.action="na.omit", CV=T)
      correct <- ifelse(fit$class==y$choice, 1, 0)
      print(mean(correct))
    })
  })
})
acc_eng = t(acc_eng)
colnames(acc_eng) = c("eng_adur","eng_f0","eng_cdur")

acc_per <- data.frame(cbind(acc_kor, acc_eng))
acc_per$eng_rel <- acc_per$eng_adur/acc_per$eng_f0

acc <- data.frame(cbind(adur_pro = acc_pro$eng_adur, f0_pro = acc_pro$eng_f0, cdur_pro = acc_pro$eng_cdur, 
                        adur_per = acc_per$eng_adur, f0_per = acc_per$eng_f0, cdur_per = acc_per$eng_cdur))

## plot by sub # 
plot.new()
plot.window(xlim=c(40,100), ylim=c(40,100))
axis(1)
axis(2)
title(xlab="Production", ylab="Perception", main="Aspiration")
text(x=acc$adur_pro, y=acc$adur_per, labels=as.character(etas$sub))
#abline(lm(adur_per~adur_pro, acc))

plot.new()
plot.window(xlim=c(40,100), ylim=c(40,100))
axis(1)
axis(2)
title(xlab="Production", ylab="Perception", main="f0")
text(x=acc$f0_pro, y=acc$f0_per, labels=as.character(etas$sub))
#abline(lm(f0_per~f0_pro, acc))

plot.new()
plot.window(xlim=c(40,100), ylim=c(40,100))
axis(1)
axis(2)
title(xlab="Production", ylab="Perception", main="Closure")
text(x=acc$cdur_pro, y=acc$cdur_per, labels=as.character(etas$sub))
#abline(lm(cdur_per~cdur_pro, acc))

# Stats (correlations)
with(acc, cor(adur_pro, adur_per))
summary(lm(adur_pro~adur_per, acc))$coefficients
with(acc, cor(f0_pro, f0_per))
summary(lm(f0_pro~f0_per, acc))$coefficients
with(acc, cor(cdur_pro, cdur_per))
summary(lm(cdur_pro~cdur_per, acc))$coefficients


