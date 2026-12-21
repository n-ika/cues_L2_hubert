# read in data
data = read.table('~/Documents/korea/pro_kor/results/results.txt',h=T)

# subset by subject, normalize pitch range
for(i in levels(data$sub)){
  r <- subset(data, sub==i)  
}
